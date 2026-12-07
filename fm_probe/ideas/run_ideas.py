#!/usr/bin/env python3
"""Run I1–I5 with the fixed F0 clusters and the Scheme A matcher."""
import subprocess
import sys
import time

from inputs import (
    HERE, MERGE_SHA, input_data, main_adapters, mask_paths,
    options, resolution_features, select_gpu,
)
from baseline import SIDES, prototypes, similarity
from evaluate import association, cluster_info
from frames import audit, camera_audit
from run_probe import csv_rows, write_csv, write_json
import scores
import numpy as np
import torch

BENCHMARKS = ("B0", "B1")
SPECS = [
    ("I1a", "top-1"), ("I1a", "top-3"), ("I1a", "top-5"),
    ("I1b", "k=10"), ("I1c", "ε=0.05 / top-20"),
    ("I2", "降分辨率"), ("I2", "原图/降分辨率 1:1"),
    ("I3", "β=0.1"), ("I3", "β=0.25"), ("I3", "β=0.5"),
]


def measure(args):
    started = time.monotonic()
    config, baseline, cache, features, labels = input_data(args)
    merge, schp = main_adapters(args.main)
    root, paths = mask_paths(args, baseline)
    merged, _, merge_stats = merge.merge_aerial_clusters(
        torch.from_numpy(features["aerial"]), labels["aerial"], mode="threshold", tau=0.7
    )
    association_labels = {"B0": labels, "B1": {**labels, "aerial": merged}}
    if not np.array_equal(labels["aerial"] < 0, merged < 0):
        raise RuntimeError("Association merge unexpectedly changed the outlier mask")
    out = args.results / args.dataset
    truth = {side: baseline.identities(side) for side in SIDES}
    records = []
    centers = {}
    stats = {}
    protos = {}
    for bench, current in association_labels.items():
        centers[bench] = [prototypes(features[side], current[side]) for side in SIDES]
        protos[bench] = similarity(*centers[bench])
        stats[bench] = [cluster_info(current[side], truth[side]) for side in SIDES]

    def record(bench, idea, variant, matrix=None):
        matches = baseline.match(*centers[bench], scores=matrix)
        summary, _ = association(matches, *(truth[side] for side in SIDES), *stats[bench])
        row = dict(dataset=args.dataset, benchmark=bench, idea=idea, variant=variant, **summary)
        records.append(row)
        write_csv(out / "association.csv", records)
        print(f"{args.dataset} {bench} {idea} {variant}: {row['correct_pairs']}/{row['pairs']}"
              f" precision={row['precision']:.5f} coverage={row['coverage']:.5f}", flush=True)
        return row

    base = record("B0", "baseline", "F0")
    previous = csv_rows(HERE.parent / "results" / args.dataset / "c1.csv")[0]
    for key in ("pairs", "correct_pairs", "shared_identities"):
        if base[key] != int(previous[key]):
            raise RuntimeError(f"{args.dataset} B0 differs from c2efd6d in {key}")
    record("B1", "baseline", "F0 + single-link τ=0.7")

    size, low = resolution_features(config, baseline, cache)
    colors = scores.foreground_histograms(cache, root, paths, schp.SCHPMaskLoader)
    bins = {side: ((values[:, :256].sum(axis=1) == 0) + 2 * (values[:, 256:].sum(axis=1) == 0))
            for side, values in colors.items()}
    hist_meta = {side: dict(mask_count=len(bins[side]),
                            empty_upper=int(np.count_nonzero(bins[side] & 1)),
                            empty_lower=int(np.count_nonzero(bins[side] & 2)))
                 for side in SIDES}

    camera = camera_audit(baseline.train)
    if not all(row["images"] == row["height_prefixed_camera_fields"] for row in camera.values()):
        raise RuntimeError("Camera field no longer matches the audited altitude-prefixed views")
    write_csv(out / "temporal.csv", audit(baseline.train, truth, labels, association_labels["B1"]))

    similarities = scores.instance_matrix(features)
    neighbors = scores.neighbors(similarities)
    transport_meta = {}
    for bench, current in association_labels.items():
        print(f"{args.dataset} {bench}: starting score variants", flush=True)
        groups = [scores.cluster_members(current[side]) for side in SIDES]
        for k, matrix in scores.cluster_topk(similarities, *groups).items():
            record(bench, "I1a", f"top-{k}", matrix)
        votes = scores.neighbor_votes(neighbors, *(current[side] for side in SIDES),
                                      tuple(map(len, groups)))
        record(bench, "I1b", "k=10", votes)
        matrix, transport_meta[bench] = scores.sinkhorn_matrix(similarities, *groups, protos[bench])
        record(bench, "I1c", "ε=0.05 / top-20", matrix)

        low_center = prototypes(low, current["ground"])
        low_score = similarity(centers[bench][0], low_center)
        record(bench, "I2", "降分辨率", low_score)
        record(bench, "I2", "原图/降分辨率 1:1", (protos[bench] + low_score) * 0.5)

        color_centers = [prototypes(colors[side], current[side]) for side in SIDES]
        hist = scores.intersection(*color_centers)
        for beta in scores.BETA:
            record(bench, "I3", f"β={beta:g}", protos[bench] + beta * hist)

    if len(records) != (len(SPECS) + 1) * len(BENCHMARKS):
        raise RuntimeError("Missing association rows")
    write_json(out / "metadata.json", dict(
        dataset=args.dataset, scheme_a_commit=baseline.revision, main_merge_commit=MERGE_SHA,
        original_clusters={side: len(centers["B0"][i]) for i, side in enumerate(SIDES)},
        aerial_merge=merge_stats, camera_audit=camera, schp_masks=str(root),
        histograms=hist_meta, sinkhorn=transport_meta, median_width_height=size,
        gpu=torch.cuda.get_device_name(0), seconds=time.monotonic() - started,
        f0_cache=str(cache),
    ))


def main():
    args = options()
    if args.phase == "report":
        from report_ideas import render
        render(args.results, HERE / "REPORT_ideas.md")
        return
    if args.dataset == "both":
        for version in ("v1", "v2"):
            subprocess.run([sys.executable, "-B", str(HERE / "run_ideas.py"),
                            *sys.argv[1:], "--dataset", version], check=True)
        if args.phase in ("all", "measure"):
            from report_ideas import render
            render(args.results, HERE / "REPORT_ideas.md")
        return
    with select_gpu(args):
        if args.phase == "resolution":
            config, baseline, cache, *_ = input_data(args)
            mask_paths(args, baseline)
            resolution_features(config, baseline, cache)
        else:
            measure(args)


if __name__ == "__main__":
    main()
