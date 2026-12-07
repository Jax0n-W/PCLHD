"""Thin adapter around the frozen Scheme A entry point."""
import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import normalize
from torch.overrides import TorchFunctionMode

SIDES = ("aerial", "ground")
EPS = 0.6
K1, K2 = 30, 6


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _hash(file)


def _hash(file):
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


class ScoreMatrix(TorchFunctionMode):
    """Supply the score at PGM's matrix product, before its original exp/cost."""
    def __init__(self, scores):
        self.scores = scores
        self.used = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.mm:
            if self.used or (args[0].shape[0], args[1].shape[1]) != self.scores.shape:
                raise RuntimeError("Unexpected matrix product in Scheme A pclhd_pgm")
            self.used = True
            return self.scores
        return func(*args, **(kwargs or {}))


class Baseline:
    def __init__(self, args):
        self.workers = 2 if args.dataset == "v1" else 0
        os.environ["PCHLD_SPARSE_RERANK"] = "0" if args.dataset == "v1" else "1"
        os.environ["PCLHD_PRETRAINED"] = str(args.resnet)
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(args.baseline))
        self.module = importlib.import_module("train_agreid")
        if Path(self.module.__file__).resolve().parent != args.baseline:
            raise RuntimeError("Imported a different train_agreid module")
        self.revision = subprocess.check_output(
            ["git", "-C", str(args.baseline), "rev-parse", "HEAD"], text=True
        ).strip()
        self.data = {
            side: self.module.get_data(name, str(args.data_root), trial=1)
            for side, name in zip(SIDES, ("agreid_ir", "agreid_rgb"))
        }
        self.train = {
            side: [(path, 0, 0) for path, _, _ in sorted(self.data[side].train)]
            for side in SIDES
        }
        for side, rows in self.train.items():
            if not rows or len({row[0] for row in rows}) != len(rows):
                raise RuntimeError(f"{side}: empty training data or duplicate paths")

    def f0(self, checkpoint):
        config = SimpleNamespace(arch="agw", features=0, dropout=0, pooling_type="gem")
        model, ema = self.module.create_model(config)
        del ema
        model.load_state_dict(self.module.load_checkpoint(str(checkpoint))["state_dict"])
        model.eval().requires_grad_(False)
        features = {}
        for side, mode in zip(SIDES, (2, 1)):
            loader = self.module.get_test_loader(
                self.data[side], 288, 144, 64, self.workers, testset=self.train[side]
            )
            extracted, _ = self.module.extract_features(model, loader, mode=mode)
            features[side] = torch.stack([extracted[row[0]] for row in self.train[side]]).numpy()
        del model
        torch.cuda.empty_cache()
        return features

    def identities(self, side):
        # The baseline relabels each view independently. Only the evaluator
        # requests original labels from the same parser so the IDs align.
        dataset = self.data[side]
        original = {path: pid for path, pid, _ in dataset._process_dir(dataset.train_dir, relabel=False)}
        return np.asarray([original[row[0]] for row in self.train[side]], dtype=np.int64)

    def cluster(self, features):
        distances = self.module.compute_jaccard_distance(
            torch.from_numpy(features), k1=K1, k2=K2, search_option=3
        )
        labels = self.module.DBSCAN(
            eps=EPS, min_samples=4, metric="precomputed", n_jobs=-1
        ).fit_predict(distances)
        del distances
        return labels

    def match(self, aerial, ground, scores=None):
        if not len(aerial) or not len(ground):
            return []
        if scores is None:
            a2g, g2a = self.module.pclhd_pgm(aerial, ground)
        else:
            # PGM places the larger view first, placing ground first on ties.
            expected = scores if len(aerial) > len(ground) else scores.T
            with ScoreMatrix(expected.contiguous()) as supplied:
                a2g, g2a = self.module.pclhd_pgm(aerial, ground)
            if not supplied.used:
                raise RuntimeError("Scheme A PGM did not consume the fused scores")
        return sorted(set(a2g.items()) | {(a, g) for g, a in g2a.items()})


def prototypes(features, labels):
    # PGM consumes the same per-cluster mean as the Stage-2 worker.
    clusters = np.unique(labels[labels >= 0])
    if not len(clusters):
        return torch.empty((0, features.shape[1]))
    if not np.array_equal(clusters, np.arange(len(clusters))):
        raise ValueError("Expected contiguous DBSCAN labels")
    tensor = torch.from_numpy(features)
    return torch.stack([tensor[labels == cluster].mean(0) for cluster in clusters])


def similarity(aerial, ground):
    return normalize(aerial, dim=1) @ normalize(ground, dim=1).T
