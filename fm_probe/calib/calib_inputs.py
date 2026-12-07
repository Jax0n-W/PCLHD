"""Resolve the recorded Scheme A checkpoints and cache frozen train features."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ideas"))
sys.path.insert(0, str(HERE.parent))

from inputs import Downsample, RUNTIME, input_data, select_gpu
from baseline import SIDES, sha256
from run_probe import DEFAULT_SCHEME, HOST_ROOT, cache_save, cluster_arrays

VERSIONS = ("v1", "v2")
GROUPS = ("base", "merge", "conf")
STAGES = ("best", "final")
TARGET_EPOCHS = 50


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*VERSIONS, "both"), default="both")
    parser.add_argument("--phase", choices=("all", "prefetch", "measure", "report"), default="all")
    parser.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME)
    parser.add_argument("--main", type=Path, default=HOST_ROOT / "code/PCLHD-am")
    parser.add_argument("--datasets", type=Path, default=HOST_ROOT / "dataset")
    parser.add_argument("--cache", type=Path, default=RUNTIME / "cache")
    parser.add_argument("--model-dir", type=Path, default=RUNTIME / "models")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not args.gpu or "," in args.gpu or args.workers < 0:
        parser.error("Select one GPU and a nonnegative worker count.")
    return args


def run_sources(args):
    for group in GROUPS:
        path = args.scheme / "runs" / args.dataset / f"{group}_s1"
        scope = "scheme_a"
        if args.dataset == "v2" and group == "conf" and not path.is_dir():
            path = args.scheme / "smoke" / "v2" / "conf"
            scope = "smoke"
        command = (path / "command.txt").read_text().strip()
        commit = (path / "commit.txt").read_text().strip()
        epochs = int(re.findall(r"--epochs (\d+)", command)[-1])
        iters = int(re.search(r"--iters (\d+)", command).group(1))
        if (group == "merge") != (" --aerial-merge " in f" {command} "):
            raise ValueError(f"Unexpected archive command for {path}")
        if (group == "conf") != (" --confident-cross " in f" {command} "):
            raise ValueError(f"Unexpected archive command for {path}")
        if not re.search(r"--seed 1(?: |$)", command):
            raise ValueError(f"Seed 1 not found in {path}")
        log = path / "train.log"
        metrics = test_log(log, args.dataset)
        for stage in STAGES:
            filename = "model_best.pth.tar" if stage == "best" else "checkpoint.pth.tar"
            yield dict(
                dataset=args.dataset, group=group, stage=stage, scope=scope, training_commit=commit,
                checkpoint=str(path / "agreid_s2" / "1" / filename), log=str(log),
                requested_epochs=epochs, iters_per_epoch=iters, metrics=metrics,
            )


def test_log(path, version):
    result = {}
    epoch = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if version == "v2":
            match = re.match(r"EPOCH\s+(\d+)\s+(A2C|C2A|A2W|W2A)\s+Rank-1\s+([\d.]+)%", line)
            if match:
                epoch, protocol, r1 = match.groups()
                result.setdefault(int(epoch), {}).setdefault(protocol, float(r1))
        else:
            marker = re.match(r"==> Statistics for IR epoch (\d+):", line)
            if marker:
                epoch = int(marker[1]) + 1
            match = re.search(r"^FC:\s+Rank-1:\s*([\d.]+)%", line)
            if match and epoch is not None:
                result.setdefault(epoch, {}).setdefault("G2A", float(match[1]))
    return result


def extract_checkpoint(args, baseline, root, source, size=None):
    checkpoint = Path(source["checkpoint"])
    digest = sha256(checkpoint)
    work = root / "calib" / digest
    work.mkdir(parents=True, exist_ok=True)
    metadata = work / "checkpoint_epoch.txt"
    paths = {side: work / f"F0_{side}.npy" for side in SIDES}
    low = work / f"I2_{size[0]}x{size[1]}_ground.npy" if size else None
    needed = [side for side in SIDES if not paths[side].exists()]
    need_low = low is not None and not low.exists()
    if needed or need_low or not metadata.exists():
        saved = baseline.module.load_checkpoint(str(checkpoint))
        epoch = int(saved["epoch"])
        metadata.write_text(f"{epoch}\n", encoding="ascii")
        if needed or need_low:
            model, ema = baseline.module.create_model(
                SimpleNamespace(arch="agw", features=0, dropout=0, pooling_type="gem")
            )
            del ema
            model.load_state_dict(saved["state_dict"])
            del saved
            model.eval().requires_grad_(False)
            extractions = [(side, paths[side], False) for side in needed]
            if need_low:
                extractions.append(("ground", low, True))
            for side, file, reduce_resolution in extractions:
                print(f"{source['dataset']} {source['group']} {source['stage']} {side}"
                      f" {'downsampled' if reduce_resolution else 'original'}", flush=True)
                loader = baseline.module.get_test_loader(
                    baseline.data[side], 288, 144, 64, args.workers, testset=baseline.train[side]
                )
                if reduce_resolution:
                    default = loader.dataset.transform
                    loader.dataset.transform = baseline.module.T.Compose([Downsample(size), default])
                encoded, _ = baseline.module.extract_features(
                    model, loader, mode=2 if side == "aerial" else 1
                )
                cache_save(file, torch.stack([encoded[row[0]] for row in baseline.train[side]]).numpy())
            del model
            torch.cuda.empty_cache()
    epoch = int(metadata.read_text())
    directions = source["metrics"].get(epoch, {})
    primary = "G2A" if args.dataset == "v1" else "C2A"
    if primary not in directions:
        raise RuntimeError(f"Missing logged {primary} R1 for saved epoch {epoch}: {checkpoint}")
    row = {key: value for key, value in source.items() if key != "metrics"}
    row.update(checkpoint_sha256=digest, epoch_1based=epoch, primary_protocol=primary,
               test_r1=directions[primary],
               mean_4dir_r1=sum(directions.values()) / 4 if len(directions)==4 else None,
               training_status="smoke" if source["scope"]=="smoke" else (
                   "interrupted" if max(source["metrics"]) < TARGET_EPOCHS else "completed"
               ))
    features = {side: np.load(path, allow_pickle=False) for side, path in paths.items()}
    if any(len(features[side]) != len(baseline.train[side]) for side in SIDES):
        raise ValueError(f"Unexpected Stage-2 feature rows in {work}")
    labels = cluster_arrays(baseline, work, "F0", features)
    low_features = np.load(low, allow_pickle=False) if low is not None else None
    return row, features, labels, low_features


def aerial_size(baseline):
    sizes = []
    for path, _, _ in baseline.train["aerial"]:
        with Image.open(path) as image:
            sizes.append(image.size)
    return tuple(map(int, np.floor(np.median(sizes, axis=0) + 0.5)))


def prefetch(args):
    _, baseline, cache, *_ = input_data(args)
    size = aerial_size(baseline)
    for source in run_sources(args):
        target = size if (source["group"], source["stage"]) == ("base", "final") else None
        extract_checkpoint(args, baseline, cache, source, target)


if __name__ == "__main__":
    args = options()
    if args.dataset == "both":
        for version in VERSIONS:
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                            *sys.argv[1:], "--dataset", version], check=True)
    else:
        with select_gpu(args):
            prefetch(args)
