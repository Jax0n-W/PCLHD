#!/usr/bin/env python3
"""Run the train-only feature and association probe on one GPU."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
HOST_ROOT = Path("/root/autodl-tmp/wjj")
DEFAULT_SCHEME = HOST_ROOT / "replays/qzA_20261204-2149"
VERSIONS = ("v1", "v2")
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
BETAS = (0.25, 0.5)
SCHEME_COMMITS = {
    "v1": "0bb227ad9bb5ec911f6a6449f48d5c07fe821b81",
    "v2": "24cb5796cdf46032674ccae69a964f1bdfd26530",
}
STAGE1_HASHES = {
    "v1": "acf7d03153756074cd14b5603bad4002d7c27866e6b3fd1353b192cdbd965a3a",
    "v2": "375bc03e747165dca00a0e559673a87ec705898c94e4a7b7791526fdcdaa165a",
}
RESNET_HASH = "19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*VERSIONS, "both"), required=True)
    parser.add_argument("--phase", choices=("all", "features", "screen", "full", "report"), default="all")
    parser.add_argument("--scheme", type=Path, default=DEFAULT_SCHEME)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--attributes", type=Path)
    parser.add_argument("--resnet", type=Path)
    parser.add_argument("--model-dir", type=Path, default=HOST_ROOT / "fm-probe-runtime/models")
    parser.add_argument("--cache", type=Path, default=HOST_ROOT / "fm-probe-runtime/cache")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--gpu", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.dataset == "both" and any((args.baseline, args.data_root, args.checkpoint, args.attributes)):
        parser.error("Data-specific overrides require --dataset v1 or v2.")
    if not args.gpu or "," in args.gpu:
        parser.error("--gpu must select exactly one GPU.")
    return args


def version_args(args, version):
    config = argparse.Namespace(**vars(args))
    config.dataset = version
    root = args.scheme.resolve()
    config.baseline = (args.baseline or root / f"baseline_{version}").resolve()
    config.data_root = (args.data_root or root / "views" / version).absolute()
    config.checkpoint = (args.checkpoint or root / "stage1" / version / "model_best.pth.tar").resolve()
    config.resnet = (args.resnet or root / "stage1/resnet50-19c8e357.pth").resolve()
    attrs = ("AGreid_test/qut_attribute_v4_88_attributes.mat" if version == "v1"
             else "AG-ReID.v2/qut_attribute_v8.mat")
    config.attributes = (args.attributes or HOST_ROOT / "dataset" / attrs).resolve()
    return config


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def cache_save(path, array):
    import numpy as np

    if not np.isfinite(array).all():
        raise ValueError(f"Nonfinite values in {path.name}")
    temp = path.with_suffix(".partial")
    with temp.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
    temp.replace(path)


def baseline_context(config):
    from baseline import Baseline, SIDES, sha256
    from foundation import MODELS, model_path

    for path in (config.baseline, config.data_root, config.checkpoint, config.resnet):
        if not path.exists():
            raise FileNotFoundError(path)
    checkpoint_hash = sha256(config.checkpoint)
    if checkpoint_hash != STAGE1_HASHES[config.dataset] or sha256(config.resnet) != RESNET_HASH:
        raise RuntimeError(f"{config.dataset}: weights differ from the recorded Scheme A checkpoints")
    baseline = Baseline(config)
    if baseline.revision != SCHEME_COMMITS[config.dataset]:
        raise RuntimeError(f"{config.dataset}: unexpected Scheme A baseline commit {baseline.revision}")
    for kind, filename in (("F1", "pytorch_model.bin"), ("F2", "model.safetensors")):
        folder = model_path(config.model_dir, kind)
        hub = json.loads((folder / "hub.json").read_text(encoding="utf-8"))
        if (hub["id"], hub["sha"]) != MODELS[kind]:
            raise RuntimeError(f"{kind}: unexpected model revision")
        blobs = {item["rfilename"]: item for item in hub["siblings"]}
        for asset, item in blobs.items():
            file = folder / asset
            if not file.is_file():
                continue
            if "lfs" in item:
                actual = sha256(file)
                expected = item["lfs"]["sha256"]
            elif "blobId" in item:
                content = file.read_bytes()
                actual = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                expected = item["blobId"]
            else:
                raise RuntimeError(f"No published hash for {file}")
            if actual != expected:
                raise RuntimeError(f"Checksum mismatch for {file}")
        if not (folder / filename).is_file():
            raise FileNotFoundError(folder / filename)

    manifest = hashlib.sha256()
    for side in SIDES:
        for path, _, _ in baseline.train[side]:
            stat = Path(path).stat()
            manifest.update(f"{side}\t{path}\t{stat.st_size}\t{stat.st_mtime_ns}\n".encode())
    for filename in ("baseline.py", "foundation.py", "run_probe.py"):
        manifest.update((HERE / filename).read_bytes())
    manifest.update(checkpoint_hash.encode())
    manifest.update(baseline.revision.encode())
    cache = config.cache / config.dataset / manifest.hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    return baseline, cache, checkpoint_hash


def feature_arrays(baseline, cache, config):
    import numpy as np
    from baseline import SIDES
    from foundation import PREPS, extract

    paths = {("F0", "baseline", side): cache / f"F0_{side}.npy" for side in SIDES}
    for kind in ("F1", "F2", "F3"):
        for prep in PREPS:
            for side in SIDES:
                paths[kind, prep, side] = cache / f"{kind}_{prep}_{side}.npy"

    if any(not paths["F0", "baseline", side].exists() for side in SIDES):
        for side, values in baseline.f0(config.checkpoint).items():
            cache_save(paths["F0", "baseline", side], values)
    for kind, produced in (("F1", {"F1", "F3"}), ("F2", {"F2"})):
        if any(not path.exists() for key, path in paths.items() if key[0] in produced):
            for key, values in extract(baseline, kind, config.model_dir, config.batch_size, config.workers).items():
                cache_save(paths[key], values)
    arrays = {key: np.load(path, allow_pickle=False) for key, path in paths.items()}
    for key, values in arrays.items():
        if len(values) != len(baseline.train[key[-1]]) or not np.isfinite(values).all():
            raise ValueError(f"Invalid cached features for {key}")
    return arrays


def cluster_arrays(baseline, cache, name, view_features):
    import numpy as np
    from baseline import SIDES

    labels = {}
    for side in SIDES:
        path = cache / f"clusters_{name}_{side}.npy"
        if not path.exists():
            start = time.monotonic()
            print(f"Clustering {name} {side}, n={len(view_features[side])}", flush=True)
            cache_save(path, baseline.cluster(view_features[side]))
            print(f"Clustered {name} {side} in {time.monotonic() - start:.1f}s", flush=True)
        labels[side] = np.load(path, allow_pickle=False)
    return labels


def view(features, kind, prep):
    from baseline import SIDES
    from evaluate import unit

    return {
        side: unit(features[kind, prep, side]) if kind == "F3" else features[kind, prep, side]
        for side in SIDES
    }


def record_pairs(baseline, labels, features, truth, method, scores=None):
    from baseline import SIDES, prototypes
    from evaluate import association, cluster_info

    aerial, ground = SIDES
    centers = [prototypes(features[side], labels[side]) for side in SIDES]
    pairs = baseline.match(*centers, scores=scores)
    summary, strata = association(
        pairs, truth[aerial], truth[ground],
        cluster_info(labels[aerial], truth[aerial]), cluster_info(labels[ground], truth[ground]),
    )
    return {**method, **summary}, [{**method, **row} for row in strata]


def parameters(kind):
    yield from (("alpha", weight) for weight in ALPHAS[1:])
    if kind == "F3":
        yield from (("beta", weight) for weight in BETAS)


def method(kind, prep, family, weight):
    return dict(method="F0" if kind == "F0" else f"{kind}/{prep}/{family}={weight:g}",
                feature=kind, input=prep, fusion=family, weight=weight)


def screen(config, baseline, features, cache, out):
    from baseline import SIDES, prototypes, similarity
    from evaluate import annotation_rows, association, attribute_accuracy, attribute_auc, cluster_info, clustering, retrieval
    from foundation import PREPS

    raw = view(features, "F0", "baseline")
    f0_labels = cluster_arrays(baseline, cache, "F0", raw)
    truth = {side: baseline.identities(side) for side in SIDES}
    aerial, ground = SIDES
    f0_centers = [prototypes(raw[side], f0_labels[side]) for side in SIDES]
    f0_scores = similarity(*f0_centers)
    base_pairs = baseline.match(*f0_centers)
    # Confirm the score-injection adapter reproduces the original matcher at alpha=0.
    if baseline.match(*f0_centers, scores=f0_scores) != base_pairs:
        raise RuntimeError("Score adapter differs from the baseline at alpha=0")
    fixed_info = {side: cluster_info(f0_labels[side], truth[side]) for side in SIDES}
    c1, groups, clusters, ranks, attr_acc, attr_auc = [], [], [], [], [], []
    f0_method = method("F0", "baseline", "alpha", 0.0)

    def c1_result(spec, pairs):
        summary, strata = association(
            pairs, truth[aerial], truth[ground], fixed_info[aerial], fixed_info[ground]
        )
        c1.append({**spec, **summary})
        groups.extend({**spec, **row} for row in strata)

    c1_result(f0_method, base_pairs)
    annotations = {
        side: annotation_rows(config.attributes, [path for path, _, _ in baseline.train[side]])
        for side in SIDES
    }
    variants = [("F0", "baseline")] + [(kind, prep) for kind in ("F1", "F2", "F3") for prep in PREPS]
    for kind, prep in variants:
        vf = view(features, kind, prep)
        labels = f0_labels if kind == "F0" else cluster_arrays(baseline, cache, f"{kind}_{prep}", vf)
        for side in SIDES:
            clusters.append(dict(feature=kind, input=prep, view=side, **clustering(labels[side], truth[side])))
        if kind != "F3":
            for a, b, direction in ((aerial, ground, "A2G"), (ground, aerial, "G2A")):
                print(f"Retrieval {config.dataset} {kind} {prep} {direction}", flush=True)
                ranks.append(dict(feature=kind, input=prep, direction=direction, **retrieval(vf[a], vf[b], truth[a], truth[b])))
        if kind == "F0":
            continue
        scores = similarity(*(prototypes(vf[side], f0_labels[side]) for side in SIDES))
        for family, weight in parameters(kind):
            fused = (1 - weight) * f0_scores + weight * scores if family == "alpha" else f0_scores + weight * scores
            c1_result(method(kind, prep, family, weight), baseline.match(*f0_centers, scores=fused))
        if kind == "F3":
            for side in SIDES:
                attrs, rows = annotations[side]
                attr_acc.extend(
                    dict(feature=kind, input=prep, view=side, **row)
                    for row in attribute_accuracy(features[kind, prep, side], attrs, rows)
                )
            attr_auc.append(dict(feature=kind, input=prep, **attribute_auc(vf[aerial], vf[ground], truth[aerial], truth[ground])))
        for key, rows in (("retrieval", ranks), ("clustering", clusters), ("c1", c1),
                          ("c1_strata", groups), ("attribute_accuracy", attr_acc), ("attribute_auc", attr_auc)):
            write_csv(out / f"{key}.csv", rows)


def full(baseline, features, cache, out, choices):
    import numpy as np
    from baseline import SIDES
    from evaluate import unit

    raw = view(features, "F0", "baseline")
    truth = {side: baseline.identities(side) for side in SIDES}
    rows = []
    base_labels = cluster_arrays(baseline, cache, "F0", raw)
    base, _ = record_pairs(baseline, base_labels, raw, truth, method("F0", "baseline", "alpha", 0.0))
    rows.append(base)
    for kind, preps in choices.items():
        for prep in preps:
            fm = view(features, kind, prep)
            for family, weight in parameters(kind):
                if family == "alpha" and weight == 1:
                    fused = fm
                    key = f"{kind}_{prep}"
                else:
                    mix = weight if family == "alpha" else weight / (1 + weight)
                    fused = {
                        side: np.concatenate((np.sqrt(1 - mix) * unit(raw[side]),
                                              np.sqrt(mix) * unit(fm[side])), axis=1).astype(np.float32)
                        for side in SIDES
                    }
                    key = f"{kind}_{prep}_{family}_{weight:g}"
                labels = cluster_arrays(baseline, cache, key, fused)
                row, _ = record_pairs(baseline, labels, fused, truth, method(kind, prep, family, weight))
                rows.append(row)
                write_csv(out / "c2.csv", rows)


def joint_inputs(results, datasets):
    from foundation import PREPS

    if not all((results / v / "screen.json").exists() for v in VERSIONS):
        return {kind: PREPS for kind in ("F1", "F2", "F3")}
    values = [csv_rows(results / v / "c1.csv") for v in VERSIONS]
    choices = {}
    for kind in ("F1", "F2", "F3"):
        def score(prep):
            return sum(float(next(
                row["precision"] for row in rows if row["method"] == method(kind, prep, "alpha", 1)["method"]
            )) for rows in values)
        choices[kind] = (max(PREPS, key=score),)
    return choices


def run(config, phase, choices=None):
    import torch
    from baseline import SIDES
    from foundation import MODELS, PROMPTS

    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA device is required")
    torch.backends.cudnn.benchmark = True
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    started = time.monotonic()
    baseline, cache, checkpoint_hash = baseline_context(config)
    features = feature_arrays(baseline, cache, config)
    if phase == "features":
        return
    out = config.results / config.dataset
    if phase == "screen":
        screen(config, baseline, features, cache, out)
    else:
        full(baseline, features, cache, out, choices)
    write_json(out / f"{phase}.json", dict(
        dataset=config.dataset, baseline=str(config.baseline), baseline_revision=baseline.revision,
        train_view=str(config.data_root), train_counts={side: len(baseline.train[side]) for side in SIDES},
        checkpoint=str(config.checkpoint), checkpoint_sha256=checkpoint_hash, attrs=str(config.attributes),
        python=sys.executable, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
        cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"], models=MODELS, prompts=PROMPTS,
        seconds=time.monotonic() - started, c2_inputs=choices,
    ))


def main():
    args = arguments()
    if args.phase == "report":
        from report import report
        report(args.results, HERE)
        return
    args.cache.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    children = VERSIONS if args.dataset == "both" else (args.dataset,)
    if len(children) == 2 or args.phase == "all":
        import subprocess

        phases = ("screen", "full") if args.phase == "all" else (args.phase,)
        for phase in phases:
            for version in children:
                switches = sys.argv[1:]
                command = [sys.executable, "-B", str(Path(__file__).resolve()), *switches,
                           "--dataset", version, "--phase", phase]
                subprocess.run(command, check=True)
        if args.phase == "all" and all((args.results / v / "full.json").exists() for v in VERSIONS):
            from report import report
            report(args.results, HERE)
        return
    with (args.cache / "probe.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        choices = joint_inputs(args.results, children) if args.phase == "full" else None
        run(version_args(args, args.dataset), args.phase, choices)


if __name__ == "__main__":
    main()
