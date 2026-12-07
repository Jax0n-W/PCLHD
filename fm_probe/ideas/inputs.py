"""Inputs shared by the ideas, including the resolution intervention."""
import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from baseline import SIDES
from run_probe import (
    DEFAULT_SCHEME, HOST_ROOT, baseline_context, cache_save, cluster_arrays, version_args,
)

RUNTIME = HOST_ROOT / "fm-probe-runtime"
V1_MASKS = "AGreid_train_SCHP"
V2_MASKS = "AG-ReID.v2_SCHP/train_all"
MERGE_SHA = "94c57d6358c738805f49e0b06953fb1bb26326ca"


def options():
    parser = argparse.ArgumentParser(description="Offline cross-view association ideas")
    parser.add_argument("--dataset", choices=("v1", "v2", "both"), default="both")
    parser.add_argument("--phase", choices=("all", "resolution", "measure", "report"), default="all")
    parser.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME)
    parser.add_argument("--main", type=Path, default=HOST_ROOT / "code/PCLHD-am")
    parser.add_argument("--cache", type=Path, default=RUNTIME / "cache")
    parser.add_argument("--model-dir", type=Path, default=RUNTIME / "models")
    parser.add_argument("--datasets", type=Path, default=HOST_ROOT / "dataset")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    args = parser.parse_args()
    if not args.gpu or "," in args.gpu:
        parser.error("Select exactly one GPU.")
    return args


def input_data(args):
    for name in ("baseline", "data_root", "checkpoint", "resnet", "attributes"):
        setattr(args, name, None)
    config = version_args(args, args.dataset)
    baseline, cache, _ = baseline_context(config)
    features = {}
    for side in SIDES:
        path = cache / f"F0_{side}.npy"
        if not path.is_file():
            for view, values in baseline.f0(config.checkpoint).items():
                cache_save(cache / f"F0_{view}.npy", values)
            break
    for side in SIDES:
        features[side] = np.load(cache / f"F0_{side}.npy", allow_pickle=False)
        if len(features[side]) != len(baseline.train[side]):
            raise RuntimeError(f"Unexpected F0 cache row count for {side}")
    labels = cluster_arrays(baseline, cache, "F0", features)
    return config, baseline, cache, features, labels


def load_main_file(main, relative, module_name):
    path = (main / relative).resolve(strict=True)
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(main.resolve()))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


def main_adapters(main):
    revision = subprocess.check_output(["git", "-C", str(main), "rev-parse", "HEAD"], text=True).strip()
    if revision != MERGE_SHA:
        raise RuntimeError(f"Expected the association-only merge revision {MERGE_SHA}, found {revision}")
    merge = load_main_file(main, "clustercontrast/aerial_merge.py", "ideas_aerial_merge")
    schp = load_main_file(main, "clustercontrast/utils/data/schp_mask_loader.py", "ideas_schp_mask_loader")
    return merge, schp


def mask_paths(args, baseline):
    masks = args.datasets / (V1_MASKS if args.dataset == "v1" else V2_MASKS)
    mapped = {}
    for side in SIDES:
        paths = []
        for name, _, _ in baseline.train[side]:
            image = Path(name)
            if args.dataset == "v1":
                mask = masks / f"{side}_modify/1/bounding_box_train/{image.stem}.png"
            else:
                raw = image.resolve()
                mask = masks / raw.parent.name / f"{raw.stem}.png"
            if not mask.is_file():
                raise FileNotFoundError(f"SCHP mask not found for {image} at {mask}")
            paths.append((image, mask))
        mapped[side] = paths
    return masks, mapped


class Downsample:
    def __init__(self, size):
        self.size = size

    def __call__(self, image):
        return image.resize(self.size, Image.Resampling.BICUBIC)


def resolution_features(config, baseline, cache):
    sizes = []
    for path, _, _ in baseline.train["aerial"]:
        with Image.open(path) as image:
            sizes.append(image.size)
    width, height = np.floor(np.median(np.asarray(sizes), axis=0) + 0.5).astype(int)
    size = int(width), int(height)
    path = cache / f"ideas_i2_bicubic_{width}x{height}_ground.npy"
    if not path.exists():
        print(f"{config.dataset} I2 median original aerial size: {width}x{height}", flush=True)
        from types import SimpleNamespace

        model, ema = baseline.module.create_model(
            SimpleNamespace(arch="agw", features=0, dropout=0, pooling_type="gem")
        )
        del ema
        model.load_state_dict(baseline.module.load_checkpoint(str(config.checkpoint))["state_dict"])
        model.eval().requires_grad_(False)
        loader = baseline.module.get_test_loader(
            baseline.data["ground"], 288, 144, 64, baseline.workers, testset=baseline.train["ground"]
        )
        transform = loader.dataset.transform
        loader.dataset.transform = baseline.module.T.Compose([Downsample(size), transform])
        encoded, _ = baseline.module.extract_features(model, loader, mode=1)
        cache_save(path, torch.stack([encoded[row[0]] for row in baseline.train["ground"]]).numpy())
        del model
        torch.cuda.empty_cache()
    downsampled = np.load(path, allow_pickle=False)
    if len(downsampled) != len(baseline.train["ground"]):
        raise ValueError("I2 cached row count does not match the ground split")
    return size, downsampled


def select_gpu(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible GPU is needed")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    args.cache.mkdir(parents=True, exist_ok=True)
    lock = (args.cache / "probe.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock
