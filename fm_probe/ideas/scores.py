"""Unsupervised association score variants for fixed clusters."""
from collections import defaultdict

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from baseline import SIDES
from run_probe import cache_save

TOP_K = (1, 3, 5)
NN_K = 10
OT_EPS = 0.05
OT_CANDIDATES = 20
OT_TOL = 1e-4
OT_ITERS = 300
BETA = (0.1, 0.25, 0.5)


def cluster_members(labels):
    unique = np.unique(labels[labels >= 0])
    if not np.array_equal(unique, np.arange(len(unique))):
        raise ValueError("Expected contiguous cluster IDs")
    return [np.flatnonzero(labels == label) for label in unique]


def size_bin(size):
    return 1 << (int(size) - 1).bit_length()


def pack_members(groups, width, device):
    index = np.zeros((len(groups), width), dtype=np.int64)
    valid = np.zeros_like(index, dtype=bool)
    for i, group in enumerate(groups):
        index[i, :len(group)] = group
        valid[i, :len(group)] = True
    return torch.as_tensor(index, device=device), torch.as_tensor(valid, device=device)


@torch.no_grad()
def instance_matrix(features):
    vectors = [normalize(torch.from_numpy(features[side]).cuda(), dim=1) for side in SIDES]
    return vectors[0] @ vectors[1].T


@torch.no_grad()
def cluster_topk(cosine, aerial, ground):
    grouped = defaultdict(list)
    for j, members in enumerate(ground):
        grouped[size_bin(len(members))].append(j)
    packed = [
        (j, *pack_members([ground[i] for i in j], width, cosine.device))
        for width, j in grouped.items()
    ]
    result = cosine.new_empty((len(TOP_K), len(aerial), len(ground)))
    for i, members in enumerate(aerial):
        cross = cosine[torch.as_tensor(members, device=cosine.device)]
        for columns, index, valid in packed:
            block = cross[:, index].masked_fill(~valid[None], -torch.inf)
            by_ground = block.transpose(0, 1).flatten(1)
            top = by_ground.topk(min(max(TOP_K), by_ground.shape[1]), dim=1).values
            available = top.isfinite()
            top.masked_fill_(~available, 0)
            for row, k in enumerate(TOP_K):
                result[row, i, columns] = top[:, :k].sum(1) / available[:, :k].sum(1)
    return {k: result[i].cpu() for i, k in enumerate(TOP_K)}


@torch.no_grad()
def neighbors(cosine):
    return cosine.topk(NN_K, dim=1).indices, cosine.T.topk(NN_K, dim=1).indices


@torch.no_grad()
def neighbor_votes(knn, a_labels, g_labels, sizes):
    a, g = [torch.as_tensor(labels, device=knn[0].device) for labels in (a_labels, g_labels)]
    na, ng = sizes
    counts = torch.zeros(na * ng, device=a.device, dtype=torch.int64)
    for direction, indexes in enumerate(knn):
        left, right = (a[:, None].expand_as(indexes), g[indexes]) if direction == 0 else (
            a[indexes], g[:, None].expand_as(indexes)
        )
        valid = (left >= 0) & (right >= 0)
        counts += torch.bincount(left[valid] * ng + right[valid], minlength=na * ng)
    count_a = torch.bincount(a[a >= 0], minlength=na)
    count_g = torch.bincount(g[g >= 0], minlength=ng)
    maximum = NN_K * (count_a[:, None] + count_g[None])
    return (counts.reshape(na, ng) / maximum).cpu()


@torch.no_grad()
def transport(cosine, a_valid, g_valid):
    live = a_valid[:, :, None] & g_valid[:, None, :]
    kernel = torch.exp((cosine.clamp(-1, 1) - 1) / OT_EPS).masked_fill_(~live, 0)
    p = a_valid / a_valid.sum(1, keepdim=True)
    q = g_valid / g_valid.sum(1, keepdim=True)
    v = q.clone()
    min_scale = torch.finfo(kernel.dtype).tiny
    error = float("inf")
    for iteration in range(1, OT_ITERS + 1):
        u = p / (kernel @ v.unsqueeze(-1)).squeeze(-1).clamp_min(min_scale)
        v = q / (kernel.transpose(1, 2) @ u.unsqueeze(-1)).squeeze(-1).clamp_min(min_scale)
        if iteration % 15 == 0:
            error = float((u * (kernel @ v.unsqueeze(-1)).squeeze(-1) - p).abs().sum(1).max())
            if error <= OT_TOL:
                break
    if not np.isfinite(error):
        raise FloatingPointError("Nonfinite Sinkhorn marginal residual")
    coupling = u[:, :, None] * kernel * v[:, None, :]
    return (coupling * cosine).sum(dim=(1, 2)), error, iteration


@torch.no_grad()
def sinkhorn_matrix(cosine, aerial, ground, prototype_scores):
    scores = prototype_scores.to(device=cosine.device).clone()
    k = min(OT_CANDIDATES, len(ground))
    top = torch.argsort(prototype_scores, dim=1, descending=True, stable=True)[:, :k].tolist()
    bins = defaultdict(list)
    for i, candidates in enumerate(top):
        for j in candidates:
            bins[size_bin(len(aerial[i])), size_bin(len(ground[j]))].append((i, j))
    max_error = 0.0
    max_iters = 0
    nonconverged_batches = 0
    for (height, width), pairs in bins.items():
        batch = max(1, min(512, 1_048_576 // (height * width)))
        for start in range(0, len(pairs), batch):
            aa, gg = zip(*pairs[start:start + batch])
            a_index, a_valid = pack_members([aerial[i] for i in aa], height, cosine.device)
            g_index, g_valid = pack_members([ground[j] for j in gg], width, cosine.device)
            values, error, iters = transport(cosine[a_index[:, :, None], g_index[:, None, :]],
                                             a_valid, g_valid)
            scores[list(aa), list(gg)] = values
            max_error = max(max_error, error)
            max_iters = max(max_iters, iters)
            nonconverged_batches += int(error > OT_TOL)
    diagnostics = dict(candidate_pairs=len(aerial) * k, max_row_l1_residual=max_error,
                       max_iterations=max_iters, batches_over_tolerance=nonconverged_batches)
    return scores.cpu(), diagnostics


def image_histogram(loader, image_path, lookup_path):
    with Image.open(image_path) as image:
        hsv = np.asarray(image.convert("HSV"))
    height, width = hsv.shape[:2]
    mask = np.asarray(loader.load(str(lookup_path), (height, width))) > 0
    ys = np.flatnonzero(mask.any(axis=1))
    histogram = np.zeros((2, 256), dtype=np.float32)
    if not len(ys):
        return histogram.ravel()
    middle = (int(ys[0]) + int(ys[-1]) + 1) // 2
    for row, section in enumerate((slice(None, middle), slice(middle, None))):
        pixels = hsv[section][mask[section]].astype(np.int32)
        bins = (pixels[:, 0] // 16) * 16 + (pixels[:, 1] // 64) * 4 + pixels[:, 2] // 64
        if len(bins):
            histogram[row] = np.bincount(bins, minlength=256) / len(bins)
    return histogram.ravel()


def foreground_histograms(cache, root, paths, loader_class):
    result = {}
    # Reuse the AGVA mask decoder on the checked mask association. Supplying
    # the exact mirrored path also disambiguates any repeated mask basename.
    class StrictMaskLoader(loader_class):
        def _find(self, img_path):
            target = img_path.with_suffix(".png")
            if not target.is_relative_to(self.mask_dir) or not target.is_file():
                raise FileNotFoundError(target)
            return target

    loader = StrictMaskLoader(str(root), strict=True)
    for side in SIDES:
        path = cache / f"ideas_i3_schp_hsv_{side}.npy"
        if not path.exists():
            print(f"I3 {side}: {len(paths[side])} SCHP masks", flush=True)
            values = np.stack([image_histogram(loader, image, mask) for image, mask in paths[side]])
            cache_save(path, values)
        result[side] = np.load(path, allow_pickle=False)
        if len(result[side]) != len(paths[side]):
            raise ValueError(f"I3 {side}: unexpected cache row count")
    return result


@torch.no_grad()
def intersection(aerial, ground):
    a, g = aerial.cuda(), ground.cuda()
    return torch.cat([torch.minimum(chunk[:, None], g[None]).sum(2).cpu() for chunk in a.split(32)])
