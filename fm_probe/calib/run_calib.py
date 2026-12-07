#!/usr/bin/env python3
"""Re-evaluate archived weights and directional pseudo-label assignments."""
import importlib
import subprocess
import sys
import time
from types import ModuleType

from calib_inputs import (
    HERE, VERSIONS, aerial_size, extract_checkpoint, options, prefetch, run_sources,
)
from inputs import input_data, main_adapters, mask_paths, resolution_features, select_gpu
from baseline import SIDES, prototypes, similarity
from calib_metrics import Scoring, centers_for, expand_merge, grouped_merge, match, size_bands
from run_probe import csv_rows, write_csv, write_json
from scores import foreground_histograms, instance_matrix, intersection, neighbor_votes, neighbors
import torch

VARIANTS = ("B0", "B1", "I1b / B0", "I1b / B1", "I2 / B0", "I2 / B1", "I3 / B0", "I3 / B1")


def module_package(root, dataset):
    name = f"_calib_scheme_a_{dataset}"
    package = ModuleType(name)
    package.__path__ = [str(root / "clustercontrast")]
    sys.modules[name] = package
    return name


def association_variants(baseline, merge, features, labels, truth, low, colors):
    merged, merge_stats = grouped_merge(merge, features, labels)
    variants = {}
    sim = instance_matrix(features)
    nearest = neighbors(sim)
    del sim
    torch.cuda.empty_cache()
    for name, current in (("B0", labels), ("B1", merged)):
        centers = centers_for(features, current)
        scoring = Scoring(current, truth)
        raw_maps = match(baseline, centers)
        variants[name] = (scoring, raw_maps)
        n_a, n_g = map(len, centers)
        if not n_a or not n_g:
            variants.update({f"{idea} / {name}": (scoring, raw_maps) for idea in ("I1b", "I2", "I3")})
            continue
        vote = neighbor_votes(nearest, *(current[side] for side in SIDES), (n_a, n_g))
        variants[f"I1b / {name}"] = (scoring, match(baseline, centers, vote))
        low_scores = similarity(centers[0], prototypes(low, current["ground"]))
        variants[f"I2 / {name}"] = (scoring, match(baseline, centers, low_scores))
        c_hist = [prototypes(colors[side], current[side]) for side in SIDES]
        fusion = similarity(*centers) + 0.1 * intersection(*c_hist)
        variants[f"I3 / {name}"] = (scoring, match(baseline, centers, fusion))
    return variants, merged, merge_stats


def confidence_maps(confidence, epoch, centers, maps):
    aerial, ground = centers
    ratio = confidence.cross_retain_ratio(epoch - 1, 0.4, 1.0, 20)
    if not len(aerial) or not len(ground):
        return maps, ratio
    values = confidence.cross_view_mapping_confidences(ground, aerial, *maps)
    filtered = tuple(confidence.retain_mapping_by_confidence(mapping, score, ratio, len(mapping))[0]
                     for mapping, score in zip(maps, values))
    return filtered, ratio


def archived_association(source, baseline, features, labels, truth, package):
    group = source["group"]
    base_centers = centers_for(features, labels)
    scope = Scoring(labels, truth)
    if group == "merge":
        module = importlib.import_module(f"{package}.qza_merge")
        grouped, _ = grouped_merge(module, features, labels)
        maps = match(baseline, centers_for(features, grouped))
        grouped_metrics = Scoring(grouped, truth).score(maps)
        actual_maps = expand_merge(module, labels, grouped, maps, base_centers)
        metrics = scope.score(actual_maps)
    elif group == "conf":
        module = importlib.import_module(f"{package}.qza_confidence")
        raw_maps = match(baseline, base_centers)
        filtered, ratio = confidence_maps(module, source["epoch_1based"], base_centers, raw_maps)
        metrics = scope.score(filtered)
        return metrics, None, ratio
    else:
        metrics = scope.score(match(baseline, base_centers))
        grouped_metrics = metrics
    return metrics, grouped_metrics, None


def measure(args):
    started = time.monotonic()
    config, baseline, cache, features, labels = input_data(args)
    merge, schp = main_adapters(args.main)
    root, masks = mask_paths(args, baseline)
    size, low = resolution_features(config, baseline, cache)
    colors = foreground_histograms(cache, root, masks, schp.SCHPMaskLoader)
    truth = {side: baseline.identities(side) for side in SIDES}
    original_scoring = Scoring(labels, truth)
    original_centers = centers_for(features, labels)
    out = args.results / args.dataset
    proposals, grouped, merge_stats = association_variants(baseline, merge, features, labels, truth, low, colors)
    previous = csv_rows(HERE.parent / "ideas" / "results" / args.dataset / "association.csv")
    expected = {(row["benchmark"], row["idea"]): (int(row["pairs"]), int(row["correct_pairs"])) for row in previous
                if row["idea"] in ("baseline", "I1b")}

    D1, ground_rows, size_rows = [], [], []
    for bench in ("B0", "B1"):
        scoring, maps = proposals[bench]
        D1.append(dict(dataset=args.dataset, benchmark=bench, **scoring.decomposition(maps)))
        rows = scoring.ground_clusters(maps)
        ground_rows.extend(dict(dataset=args.dataset, benchmark=bench, **row) for row in rows)
        size_rows.extend(dict(dataset=args.dataset, benchmark=bench, **row) for row in size_bands(rows))
    write_csv(out / "d1_decomposition.csv", D1)
    write_csv(out / "d1_ground_clusters.csv", ground_rows)
    write_csv(out / "d1_ground_size.csv", size_rows)

    d2, gaps = [], []
    for key in VARIANTS:
        scoring, maps = proposals[key]
        metrics = scoring.score(maps)
        gaps.append(dict(dataset=args.dataset, feature_stage="F0", variant=key, **metrics))
        if not key.startswith(("I2", "I3")):
            bench = key.split(" / ")[-1]
            original = expected[bench, "I1b" if key.startswith("I1b") else "baseline"]
            if (metrics["pairs"], metrics["correct_pairs"]) != original:
                raise RuntimeError(f"{args.dataset} {key}: C1 did not reproduce e527835")
            d2.append(dict(dataset=args.dataset, variant=key, mapping_scope="association", **metrics))
            if bench == "B1":
                expanded = expand_merge(merge, labels, grouped, maps, original_centers)
                d2.append(dict(dataset=args.dataset, variant=key, mapping_scope="training", **original_scoring.score(expanded)))
    write_csv(out / "d2_image_accuracy.csv", d2)
    print(f"{args.dataset} D1/D2 verified against e527835", flush=True)

    package = module_package(args.scheme / f"code_{args.dataset}", args.dataset)
    rows = []
    histories = {}
    for source in run_sources(args):
        histories[source["group"]] = source["metrics"]
        target = size if (source["group"], source["stage"]) == ("base", "final") else None
        ref, x, y, downsampled = extract_checkpoint(args, baseline, cache, source, target)
        metrics, grouped_metrics, retention = archived_association(ref, baseline, x, y, truth, package)
        grouped_fields = {f"association_{key}": grouped_metrics[key] if grouped_metrics is not None else None
                          for key in ("pairs", "correct_pairs", "precision", "image_accuracy")}
        rows.append(dict(**ref, **metrics, **grouped_fields, confidence_retention=retention))
        precision = "—" if metrics["precision"] is None else f"{metrics['precision']:.4f}"
        print(f"{args.dataset} {ref['group']} {ref['stage']} epoch={ref['epoch_1based']}"
              f" cluster={precision} images={metrics['image_accuracy']:.4f}"
              f" test={ref['test_r1']:.2f}", flush=True)
        write_csv(out / "d3_checkpoints.csv", rows)
        if target:
            late, _, _ = association_variants(baseline, merge, x, y, truth, downsampled, colors)
            gaps.extend(dict(dataset=args.dataset, feature_stage="base_final", variant=key,
                             **late[key][0].score(late[key][1])) for key in VARIANTS)
            write_csv(out / "d3_feature_stage.csv", gaps)

    common_epoch = max(histories["base"].keys() & histories["merge"].keys())
    protocol = rows[0]["primary_protocol"]
    same_epoch = {name: histories[name][common_epoch][protocol] for name in ("base", "merge")}
    write_json(out / "metadata.json", dict(
        dataset=args.dataset, f0_merge=merge_stats, aerial_median_width_height=size,
        same_epoch_test=dict(epoch=common_epoch, protocol=protocol, test_rank1=same_epoch),
        extraction_workers=args.workers, device=torch.cuda.get_device_name(0),
        seconds=time.monotonic() - started,
    ))


def main():
    args = options()
    if args.phase == "report":
        from report_calib import render
        render(args.results, HERE / "REPORT_calib.md")
    elif args.dataset == "both":
        for version in VERSIONS:
            subprocess.run([sys.executable, "-B", str(HERE / "run_calib.py"),
                            *sys.argv[1:], "--dataset", version], check=True)
        if args.phase in ("all", "measure"):
            from report_calib import render
            render(args.results, HERE / "REPORT_calib.md")
    else:
        with select_gpu(args):
            if args.phase == "prefetch":
                prefetch(args)
            else:
                measure(args)


if __name__ == "__main__":
    main()
