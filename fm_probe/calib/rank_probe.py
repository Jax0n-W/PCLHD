#!/usr/bin/env python3
"""D4: rank the correct ground prototypes under the original C1 scores."""
import subprocess
import sys
from collections import Counter

from calib_inputs import HERE, VERSIONS, extract_checkpoint, options, run_sources
from inputs import input_data, main_adapters, select_gpu
from baseline import SIDES, similarity
from calib_metrics import Scoring, centers_for, grouped_merge, match, pair_union
from run_probe import csv_rows, write_csv
import numpy as np

KS = (1, 2, 3, 5, 10)
SOFT_KS = (2, 3, 5)
TEMPERATURES = (0.05, 0.1)
RANK_LIMITS = (1, 2, 3, 5, 10)
RANK_BINS = ("1", "2", "3", "4–5", "6–10", ">10")
CSV_NAMES = ("summary", "b_rank_bins", "b_clusters", "topk", "soft")


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def ranks(scores, aerial_id, ground_id):
    # A stable sort retains ascending cluster IDs for equal FP32 scores.
    order = np.argsort(-scores, axis=1, kind="stable")
    candidates = ground_id[order]
    hits = (aerial_id[:, None] >= 0) & (candidates == aerial_id[:, None])
    reachable = hits.any(axis=1)
    first = np.zeros(len(aerial_id), dtype=np.int64)
    if reachable.any():
        first[reachable] = hits[reachable].argmax(axis=1) + 1
    return order, candidates, hits, first


def rank_distribution(first, sizes, maps, reachable, correct_ground):
    aerial_map, ground_map = maps
    errors = Counter()
    forward, reverse = set(), set()
    for a, g in pair_union(maps):
        if reachable[a] and not correct_ground(a, g):
            errors[a] += 1
            if aerial_map.get(a) == g:
                forward.add(a)
            if ground_map.get(g) == a:
                reverse.add(a)
    clusters = [
        dict(aerial_cluster=int(a), aerial_images=int(sizes[a]), best_correct_rank=int(first[a]),
             error_pairs=errors[a], aerial_to_ground_error=a in forward,
             ground_to_aerial_error=a in reverse)
        for a in sorted(errors)
    ]
    indexes = np.asarray(sorted(errors), dtype=np.int64)
    bucket = np.searchsorted(RANK_LIMITS, first[indexes], side="left")
    counts = np.bincount(bucket, minlength=len(RANK_BINS))
    bins = [
        dict(rank_bin=name, aerial_clusters=int(count), b_clusters=len(indexes),
             share=rate(int(count), len(indexes)))
        for name, count in zip(RANK_BINS, counts)
    ]
    return clusters, bins, sum(errors.values()), len(reverse - forward)


def analyze(features, labels, truth, baseline):
    centers = centers_for(features, labels)
    maps = match(baseline, centers)
    scoring = Scoring(labels, truth)
    hard = scoring.score(maps)
    score = similarity(*centers).numpy()
    a_id, g_id = ({cluster: -1 if identity is None else identity for cluster, identity in info[0].items()}
                  for info in scoring.info)
    aerial = np.asarray([a_id[i] for i in range(len(centers[0]))], dtype=np.int64)
    ground = np.asarray([g_id[j] for j in range(len(centers[1]))], dtype=np.int64)
    order, candidates, hits, first = ranks(score, aerial, ground)

    a_labels = labels["aerial"]
    valid = a_labels >= 0
    image_cluster = a_labels[valid]
    image_truth = truth["aerial"][valid]
    image_count = len(a_labels)
    sizes = np.bincount(image_cluster, minlength=len(aerial))
    reachable = first > 0
    def correct_ground(a, g):
        return aerial[a] >= 0 and aerial[a] == ground[g]

    detail, bins, b_pairs, reverse_only = rank_distribution(first, sizes, maps, reachable, correct_ground)
    hard_correct_a = sum(correct_ground(a, g) for a, g in maps[0].items())
    hard_cluster = rate(hard_correct_a, len(aerial))
    hard_image = hard["aerial_image_accuracy"]
    covered_cluster = int(reachable.sum())

    prefix = candidates[:, :max(KS)]
    own = (prefix[image_cluster] == image_truth[:, None]) & (prefix[image_cluster] >= 0)
    topk = []
    for k in KS:
        hit = hits[:, :k].any(axis=1)
        hit_clusters = int(hit.sum())
        weighted_hit = int(sizes[hit].sum())
        own_hit = int(own[:, :k].any(axis=1).sum())
        topk.append(dict(
            k=k, candidates_used=min(k, len(ground)), hit_clusters=hit_clusters,
            cluster_coverage=rate(hit_clusters, len(aerial)), eligible_cluster_coverage=rate(hit_clusters, covered_cluster),
            size_weighted_hits=weighted_hit, size_weighted_coverage=rate(weighted_hit, int(valid.sum())),
            size_weighted_all_images=rate(weighted_hit, image_count), image_hits=own_hit,
            image_coverage=rate(own_hit, image_count), eligible_aerial_clusters=covered_cluster,
            aerial_clusters=len(aerial), clustered_images=int(valid.sum()), all_images=image_count,
        ))

    soft = []
    for k in SOFT_KS:
        used = min(k, len(ground))
        logits = np.take_along_axis(score, order[:, :used], axis=1).astype(np.float64)
        for temperature in TEMPERATURES:
            if used:
                weights = np.exp((logits - logits.max(axis=1, keepdims=True)) / temperature)
                weights /= weights.sum(axis=1, keepdims=True)
                mass = (weights * hits[:, :used]).sum(axis=1)
                own_mass = float((weights[image_cluster] * own[:, :used]).sum())
            else:
                mass = np.zeros(len(aerial))
                own_mass = 0.0
            cluster_mass = rate(float(mass.sum()), len(aerial))
            image_mass = rate(own_mass, image_count)
            soft.append(dict(
                k=k, candidates_used=used, temperature=temperature, cluster_correct_mass=cluster_mass,
                eligible_cluster_correct_mass=rate(float(mass.sum()), covered_cluster),
                size_weighted_correct_mass=rate(float(mass @ sizes), int(valid.sum())),
                image_correct_mass=image_mass, hard_cluster_accuracy=hard_cluster, hard_image_accuracy=hard_image,
                soft_minus_hard_cluster=cluster_mass-hard_cluster if cluster_mass is not None else None,
                soft_minus_hard_image=image_mass-hard_image, hard_pair_precision=hard["precision"],
            ))
    summary = dict(
        aerial_clusters=len(aerial), ground_clusters=len(ground), aerial_images=image_count,
        clustered_aerial_images=int(valid.sum()), eligible_aerial_clusters=covered_cluster,
        eligible_cluster_share=rate(covered_cluster, len(aerial)),
        b_error_pairs=b_pairs, b_error_clusters=len(detail), b_reverse_only_clusters=reverse_only,
        b_rank1=sum(row["best_correct_rank"] == 1 for row in detail),
        hard_correct_aerial_clusters=int(hard_correct_a), hard_aerial_cluster_accuracy=hard_cluster,
        hard_aerial_matched_cluster_precision=rate(hard_correct_a, len(maps[0])),
        hard_aerial_image_accuracy=hard_image, hard_c1_pairs=hard["pairs"],
        hard_c1_correct=hard["correct_pairs"], hard_c1_precision=hard["precision"],
    )
    return {"summary": [summary], "b_rank_bins": bins, "b_clusters": detail, "topk": topk, "soft": soft}


def verify_reference(args, stage, bench, summary):
    if stage == "F0":
        rows = csv_rows(HERE / "results" / args.dataset / "d1_decomposition.csv")
        row = next(row for row in rows if row["benchmark"] == bench)
        columns = ("pairs", "correct", "match_cause")
        keys = ("hard_c1_pairs", "hard_c1_correct", "b_error_pairs")
    else:
        rows = csv_rows(HERE / "results" / args.dataset / "d3_feature_stage.csv")
        row = next(row for row in rows if row["feature_stage"] == "base_final" and row["variant"] == bench)
        columns = ("pairs", "correct_pairs")
        keys = ("hard_c1_pairs", "hard_c1_correct")
    if any(int(row[column]) != summary[key] for column, key in zip(columns, keys)):
        raise RuntimeError(f"{args.dataset} {stage} {bench}: does not reproduce the committed C1 control")


def measure(args):
    _, baseline, cache, f0, labels = input_data(args)
    merger, _ = main_adapters(args.main)
    truth = {side: baseline.identities(side) for side in SIDES}
    stages = [("F0", f0, labels, None)]
    checkpoint = args.scheme / "runs" / args.dataset / "base_s1/agreid_s2/1/checkpoint.pth.tar"
    if checkpoint.is_file():
        source = next(item for item in run_sources(args) if (item["group"], item["stage"]) == ("base", "final"))
        row, features, final_labels, _ = extract_checkpoint(args, baseline, cache, source)
        stages.append(("base_final", features, final_labels, row))
    records = {name: [] for name in CSV_NAMES}
    for stage, features, clusters, source in stages:
        grouped, _ = grouped_merge(merger, features, clusters)
        for bench, scope in (("B0", clusters), ("B1", grouped)):
            tables = analyze(features, scope, truth, baseline)
            summary = tables["summary"][0]
            verify_reference(args, stage, bench, summary)
            spec = dict(dataset=args.dataset, feature_stage=stage, benchmark=bench,
                        checkpoint_epoch=source["epoch_1based"] if source else 0)
            for name, groups in tables.items():
                records[name].extend({**spec, **row} for row in groups)
            print(f"{args.dataset} {stage} {bench}: b={summary['b_error_pairs']} pairs, "
                  f"{summary['b_error_clusters']} aerial clusters; rank-1={summary['b_rank1']}", flush=True)
    for name, rows in records.items():
        path = args.results / "rank" / args.dataset / f"{name}.csv"
        if name == "b_clusters" and not rows:
            fields = ["dataset", "feature_stage", "benchmark", "checkpoint_epoch", "aerial_cluster",
                      "aerial_images", "best_correct_rank", "error_pairs",
                      "aerial_to_ground_error", "ground_to_aerial_error"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(",".join(fields) + "\n", encoding="utf-8")
        else:
            write_csv(path, rows)


def main():
    args = options()
    if args.phase == "report":
        from report_rank import render
        render(args.results / "rank", HERE / "REPORT_rank.md")
    elif args.phase == "prefetch":
        raise ValueError("D4 reuses the archived feature cache; use --phase all, measure, or report.")
    elif args.dataset == "both":
        for version in VERSIONS:
            subprocess.run([sys.executable, "-B", str(HERE / "rank_probe.py"),
                            *sys.argv[1:], "--dataset", version], check=True)
        if args.phase == "all":
            from report_rank import render
            render(args.results / "rank", HERE / "REPORT_rank.md")
    else:
        with select_gpu(args):
            measure(args)


if __name__ == "__main__":
    main()
