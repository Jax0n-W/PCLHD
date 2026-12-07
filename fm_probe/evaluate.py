"""Metrics are evaluated only after features, cluster labels and pairs exist."""
from collections import Counter
from pathlib import Path
import re

import numpy as np
from scipy.io import loadmat
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score
import torch
from torch.nn.functional import normalize

from foundation import PROMPTS


def unit(features):
    return normalize(torch.from_numpy(features), dim=1).numpy()


def retrieval(query, gallery, query_id, gallery_id):
    query, gallery = unit(query), unit(gallery)
    gallery_gpu = torch.from_numpy(gallery).cuda()
    gallery_ids = torch.from_numpy(gallery_id).cuda()
    positions = torch.arange(1, len(gallery) + 1, device="cuda", dtype=torch.float64)
    common = np.isin(query_id, np.unique(gallery_id))
    correct = average_precision = 0.0
    for begin in range(0, len(query), 128):
        end = begin + 128
        eligible = common[begin:end]
        if not eligible.any():
            continue
        ids = torch.from_numpy(query_id[begin:end][eligible]).cuda()
        batch = torch.from_numpy(query[begin:end][eligible]).cuda()
        order = torch.argsort(batch @ gallery_gpu.T, dim=1, descending=True, stable=True)
        matches = ids[:, None] == gallery_ids[order]
        precision = matches.cumsum(dim=1, dtype=torch.int32) / positions
        average_precision += ((precision * matches).sum(dim=1) / matches.sum(dim=1)).sum().item()
        correct += matches[:, 0].sum().item()
    num = int(common.sum())
    return dict(queries=len(query), eligible_queries=num,
                rank1=correct / num if num else None,
                mAP=average_precision / num if num else None)


def clustering(labels, truth):
    keep = labels >= 0
    grouped = [truth[labels == cluster] for cluster in np.unique(labels[keep])]
    joint = set(zip(truth[keep].tolist(), labels[keep].tolist()))
    return dict(
        clusters=len(grouped), outlier_ratio=float(1 - keep.mean()),
        nmi=normalized_mutual_info_score(truth[keep], labels[keep]) if keep.any() else None,
        ari=adjusted_rand_score(truth[keep], labels[keep]) if keep.any() else None,
        purity=sum(Counter(group).most_common(1)[0][1] for group in grouped) / int(keep.sum())
        if keep.any() else None,
        clusters_per_identity=len(joint) / len(np.unique(truth)),
    )


def cluster_info(labels, truth):
    dominant, sizes = {}, {}
    identity_clusters = Counter()
    for cluster in np.unique(labels[labels >= 0]):
        ids = truth[labels == cluster]
        counts = Counter(ids).most_common()
        dominant[int(cluster)] = int(counts[0][0]) if len(counts) == 1 or counts[0][1] > counts[1][1] else None
        sizes[int(cluster)] = len(ids)
        identity_clusters.update(set(ids.tolist()))
    return dominant, sizes, identity_clusters


def association(pairs, aerial, ground, aerial_info, ground_info):
    a_id, size, fragments = aerial_info
    g_id = ground_info[0]
    common = len(np.intersect1d(aerial, ground))
    cutoff = float(np.median(list(size.values()))) if size else 0
    bucket = {name: [0, 0] for name in ("small", "large", "one_cluster", "multiple_clusters", "tied_dominant")}
    matched = []
    for a, g in pairs:
        who = a_id[a]
        success = who is not None and who == g_id[g]
        if success:
            matched.append(who)
        size_group = "small" if size[a] <= cutoff else "large"
        fragment_group = ("tied_dominant" if who is None else
                          "one_cluster" if fragments[who] == 1 else "multiple_clusters")
        for name in (size_group, fragment_group):
            bucket[name][0] += 1
            bucket[name][1] += int(success)
    summary = dict(
        pairs=len(pairs), correct_pairs=len(matched), shared_identities=common,
        precision=len(matched) / len(pairs) if pairs else None,
        coverage=len(matched) / common,
        unique_coverage=len(set(matched)) / common,
    )
    groups = [
        dict(group=name, pairs=n, correct_pairs=ok, precision=ok / n if n else None,
             aerial_median_size=cutoff)
        for name, (n, ok) in bucket.items()
    ]
    return summary, groups


def attribute_auc(aerial, ground, a_id, g_id):
    """All positive pairs and uniform, fixed-seed negative draws."""
    aerial, ground = unit(aerial), unit(ground)
    positive = np.concatenate([
        (aerial[a_id == pid] @ ground[g_id == pid].T).ravel()
        for pid in np.intersect1d(a_id, g_id)
    ])
    count = len(positive) * 10
    rng = np.random.default_rng(0)
    negative = np.empty(count, np.float32)
    written = 0
    while written < count:
        size = min(250_000, count - written)
        a = rng.integers(len(a_id), size=size)
        g = rng.integers(len(g_id), size=size)
        valid = a_id[a] != g_id[g]
        scores = np.einsum("ij,ij->i", aerial[a[valid]], ground[g[valid]])
        negative[written:written + len(scores)] = scores
        written += len(scores)
    scores = np.concatenate((positive, negative))
    labels = np.arange(len(scores)) < len(positive)
    return dict(positive_pairs=len(positive), negative_pairs=count, auc=roc_auc_score(labels, scores))


def annotation_rows(path, files):
    if not path or not path.is_file():
        return None, np.full(len(files), -1, dtype=int)
    attrs = loadmat(path, simplify_cells=True)["qut_attribute"]["train"]
    index = {str(value).zfill(10): i for i, value in enumerate(np.atleast_1d(attrs["image_index"]))}
    stems = {}
    for key in index:
        stems.setdefault(key[:-1], []).append(key)
    rows = []
    for file in files:
        name = Path(file).resolve().name
        raw = re.match(r"P(\d+)_?T(\d+)_?A([0-2])_?C", name, re.I)
        if raw:
            key = "".join(raw.groups())
        else:
            # The v1 view omits altitude. Join only on a unique train annotation.
            legacy = re.match(r"P(\d+)_T(\d+)_C", name, re.I)
            candidates = stems.get("".join(legacy.groups()), []) if legacy else []
            key = candidates[0] if len(candidates) == 1 else ""
        rows.append(index.get(key, -1))
    return attrs, np.asarray(rows, dtype=int)


def attribute_accuracy(features, attrs, rows):
    classifiers = {
        "lower_type": (("lowerjeans", "lowerleggins", "lowerpants"), ("lowershorts",), ("lowerskirt",)),
        "backpack": (("bagbackpack",),),
        "hat": (("headhat",),),
    }
    offset = 0
    valid = rows >= 0
    safe_rows = np.maximum(rows, 0)
    for name, prompts in PROMPTS.items():
        width = len(prompts)
        predicted = features[:, offset:offset + width].argmax(axis=1)
        offset += width
        mapping = classifiers.get(name)
        used = np.zeros(len(rows), dtype=bool)
        correct = 0
        if attrs is None:
            note = "missing train annotation file"
        elif mapping is None:
            note = "no corresponding annotation field"
        else:
            active = np.column_stack([
                np.logical_or.reduce([np.atleast_1d(attrs[field])[safe_rows] == 2 for field in fields])
                for fields in mapping
            ])
            if name == "lower_type":
                used = valid & (active.sum(axis=1) == 1)
                used &= np.atleast_1d(attrs["lowerunknown"])[safe_rows] != 2
                target = active.argmax(axis=1)
                note = "jeans/leggings/pants mapped to long pants; other types outside prompt taxonomy"
            else:
                target = np.where(active[:, 0], 0, 1)
                unknown_fields = ("bagunknown",) if name == "backpack" else ("headoccluded", "headunknown")
                used = valid.copy()
                for field in unknown_fields:
                    used &= np.atleast_1d(attrs[field])[safe_rows] != 2
                note = "unknown or occluded labels omitted"
            correct = int((predicted[used] == target[used]).sum())
        num = int(used.sum())
        yield dict(attribute=name, images=len(rows), joined=int(valid.sum()), eligible=num,
                   correct=correct, accuracy=correct / num if num else None, note=note)
