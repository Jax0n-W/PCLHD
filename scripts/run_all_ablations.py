#!/usr/bin/env python3
"""Run controlled baseline, three-domain, bridge, and confidence-aware jobs.

Only two Stage-1 jobs are trained (D=0 and D=1); their best checkpoints are
then reused by all selected Stage-2 experiments. The default selection remains
the original four experiments.
"""
from __future__ import print_function

import argparse
import os
import os.path as osp
import subprocess
import sys


ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
ENTRY = osp.join(ROOT, "train_agreid.py")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiment_runner import (
    DEFAULT_EPS, dataset_default_paths, eps_log_suffix, get_experiment_spec)
from clustercontrast.aerial_merge import (
    add_aerial_merge_arguments, add_hard_memory_arguments,
    aerial_merge_cli_args, hard_memory_cli_args,
    validate_aerial_merge_args, validate_hard_memory_args)

DEFAULT_EXPERIMENTS = ("baseline", "dynamic", "three_domain", "full")
ALL_EXPERIMENTS = DEFAULT_EXPERIMENTS + (
    "bridge", "dynamic_bridge", "confident", "dynamic_confident")
DYNAMIC_EXPERIMENTS = {
    "dynamic", "full", "dynamic_bridge", "dynamic_confident"}


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run channel-off AG-ReID.v1/v2 D/T ablations")
    parser.add_argument("--gpu", default="0")
    parser.add_argument(
        "--dataset-key", choices=("agreid", "agreidv2"),
        default="agreid")
    parser.add_argument(
        "--experiments", nargs="+", choices=ALL_EXPERIMENTS,
        default=list(DEFAULT_EXPERIMENTS))
    parser.add_argument(
        "--data-dir", default="/home/lab338/Jaxon/dataset/AGreid_train")
    parser.add_argument(
        "--logs-dir", default=osp.join(ROOT, "logs_agreid_dt"))
    parser.add_argument(
        "--mask-dir", default="",
        help="default: v1 historical path; v2 <data-dir>_SCHP/train_all")
    parser.add_argument(
        "--aerial-image-root", default="",
        help="default: v1 historical path; v2 <data-dir>/AG-ReID.v2/train_all")
    parser.add_argument(
        "--view-score-file", default="",
        help="default: v1 bundled CSV; v2 view_domain/outputs/agreidv2/...")
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--iters", type=int, default=400)
    parser.add_argument("--eps", type=float, default=DEFAULT_EPS)
    parser.add_argument(
        "--eps-all", type=float, default=None,
        help="Stage-2 ALL DBSCAN eps; defaults to --eps")
    parser.add_argument(
        "--dbscan-backend", choices=("sklearn", "fast"),
        default="sklearn")
    parser.add_argument(
        "--dump-cluster-dist-epoch", type=int, default=-1,
        help="zero-based Stage-2 epoch whose ALL distance matrix is saved")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--print-freq", type=int, default=50)
    parser.add_argument("--dynamic-agva-strict-masks", action="store_true")
    parser.add_argument("--allow-log-overwrite", action="store_true")
    parser.add_argument(
        "--bridge-score", choices=("ground_knn", "view_csv", "random"),
        default="ground_knn")
    parser.add_argument("--bridge-topk", type=int, default=10)
    parser.add_argument("--bridge-ratio", type=float, default=0.50)
    add_aerial_merge_arguments(parser)
    add_hard_memory_arguments(parser)
    parser.add_argument(
        "--bgm-fallback", choices=("pclhd", "nearest"), default="pclhd")
    parser.add_argument("--cross-retain-start", type=float, default=0.4)
    parser.add_argument("--cross-retain-end", type=float, default=1.0)
    parser.add_argument(
        "--cross-retain-ramp-epochs", type=int, default=20)
    parser.add_argument(
        "--cross-confidence", choices=("margin", "similarity"),
        default="margin")
    parser.add_argument("--log-gt-match-accuracy", action="store_true")
    parser.add_argument(
        "--cluster-lock-file", default="",
        help=("shared lock path for all selected experiments; empty uses "
              "PCLHD_CLUSTER_LOCK or disables locking"))
    parser.add_argument("--rerun-stage1", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def resolve_paths(args):
    defaults = dataset_default_paths(args.dataset_key, args.data_dir)
    args.mask_dir = args.mask_dir or defaults["mask_dir"]
    args.aerial_image_root = args.aerial_image_root or defaults["image_root"]
    args.view_score_file = args.view_score_file or defaults["view_score"]
    return args


def common_args(args):
    resolve_paths(args)
    result = [
        "--data-dir", osp.abspath(osp.expanduser(args.data_dir)),
        "--logs-dir", osp.abspath(osp.expanduser(args.logs_dir)),
        "--trial", str(args.trial),
        "--seed", str(args.seed),
        "--epochs", str(args.epochs),
        "--iters", str(args.iters),
        "--workers", str(args.workers),
        "--print-freq", str(args.print_freq),
        "--checkpoint-policy", "best",
        "--dynamic-agva-mask-dir", osp.abspath(osp.expanduser(args.mask_dir)),
        "--dynamic-agva-image-root",
        osp.abspath(osp.expanduser(args.aerial_image_root)),
        "--view-score-file", osp.abspath(osp.expanduser(args.view_score_file)),
    ]
    if args.dynamic_agva_strict_masks:
        result.append("--dynamic-agva-strict-masks")
    if args.allow_log_overwrite:
        result.append("--allow-log-overwrite")
    if args.dry_run:
        result.append("--dry-run")
    if args.dataset_key != "agreid":
        result += ["--dataset-key", args.dataset_key]
    if eps_log_suffix(args.eps):
        result += ["--eps", str(args.eps)]
    if args.dbscan_backend != "sklearn":
        result += ["--dbscan-backend", args.dbscan_backend]
    if args.cluster_lock_file:
        result += [
            "--cluster-lock-file",
            osp.abspath(osp.expanduser(args.cluster_lock_file))]
    return result


def run(command, env, dry_run):
    print("\n$ {}".format(" ".join(command)))
    if not dry_run:
        subprocess.run(command, cwd=ROOT, env=env, check=True)


def stage1_checkpoint(args, dynamic):
    prefix = "agreidv2_dt" if args.dataset_key == "agreidv2" else "agreid_dt"
    log_name = "{}_s1_d{}_channel_off_seed{}".format(
        prefix, int(dynamic), args.seed) + eps_log_suffix(args.eps)
    return osp.join(
        osp.abspath(osp.expanduser(args.logs_dir)), log_name,
        str(args.trial), "model_best.pth.tar")


def main(argv=None):
    args = build_parser().parse_args(argv)
    selected = list(dict.fromkeys(args.experiments))
    specs = [get_experiment_spec(name) for name in selected]
    supports_bridge = all(spec.get("bridge", False) for spec in specs)
    validate_hard_memory_args(args, supports_bridge=supports_bridge)
    validate_aerial_merge_args(
        args, supports_bridge=supports_bridge,
        bridge_ratio=1.0 if all(spec.get("confident_cross", False)
                                for spec in specs) else args.bridge_ratio)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    shared = common_args(args)

    needed_d = sorted({name in DYNAMIC_EXPERIMENTS for name in selected})
    for dynamic in needed_d:
        checkpoint = stage1_checkpoint(args, dynamic)
        if osp.isfile(checkpoint) and not args.rerun_stage1 and not args.dry_run:
            print("\nReuse Stage-1 best checkpoint: {}".format(checkpoint))
            continue
        stage1_experiment = "dynamic" if dynamic else "baseline"
        command = [
            sys.executable, ENTRY,
            "--experiment", stage1_experiment,
            "--run-mode", "stage1",
        ] + shared
        run(command, env, args.dry_run)
        if not args.dry_run and not osp.isfile(checkpoint):
            raise FileNotFoundError(
                "Expected Stage-1 best checkpoint not found: {}".format(
                    checkpoint))

    for experiment in selected:
        dynamic = experiment in DYNAMIC_EXPERIMENTS
        checkpoint = stage1_checkpoint(args, dynamic)
        command = [
            sys.executable, ENTRY,
            "--experiment", experiment,
            "--run-mode", "stage2",
            "--stage1-checkpoint", checkpoint,
        ] + shared
        if experiment in ("bridge", "dynamic_bridge"):
            command += [
                "--bridge-score", args.bridge_score,
                "--bridge-topk", str(args.bridge_topk),
                "--bridge-ratio", str(args.bridge_ratio),
                "--bgm-fallback", args.bgm_fallback,
            ]
            if args.log_gt_match_accuracy:
                command.append("--log-gt-match-accuracy")
        elif experiment in ("confident", "dynamic_confident"):
            command += [
                "--cross-retain-start", str(args.cross_retain_start),
                "--cross-retain-end", str(args.cross_retain_end),
                "--cross-retain-ramp-epochs",
                str(args.cross_retain_ramp_epochs),
                "--cross-confidence", args.cross_confidence,
            ]
            if args.bgm_fallback == "nearest":
                command += ["--bgm-fallback", args.bgm_fallback]
            if args.log_gt_match_accuracy:
                command.append("--log-gt-match-accuracy")
        if args.eps_all is not None:
            command += ["--eps-all", str(args.eps_all)]
        if args.dump_cluster_dist_epoch >= 0:
            command += [
                "--dump-cluster-dist-epoch",
                str(args.dump_cluster_dist_epoch)]
        command += aerial_merge_cli_args(args)
        command += hard_memory_cli_args(args)
        run(command, env, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
