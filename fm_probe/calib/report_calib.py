"""Render the D1–D3 report and directional comparison from aggregate results."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from calib_inputs import GROUPS, STAGES, VERSIONS
from run_calib import VARIANTS
from run_probe import csv_rows, write_csv

NAMES = {"base": "基线", "merge": "仅合并", "conf": "仅置信度"}
METRICS = {
    "precision": "簇 precision",
    "image_accuracy": "图片综合",
    "aerial_image_accuracy": "空→地图片",
    "ground_image_accuracy": "地→空图片",
}


def val(row, key):
    raw = row.get(key, "")
    return float(raw) if raw else None


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def pp(value):
    return "—" if value is None else f"{value:+.2f}"


def delta(left, right, key):
    a, b = val(left, key), val(right, key)
    return None if a is None or b is None else (a - b) * 100


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def flag(value):
    if value is None:
        return None
    return int(value > 1e-9) - int(value < -1e-9)


def matching_names(deltas, test_delta, keys):
    return [key for key in keys if flag(deltas[key]) is not None and flag(deltas[key]) == flag(test_delta)]


def checkpoint_status(row):
    label = dict(completed="完整运行", interrupted="中断运行", smoke="单轮 smoke")[row["training_status"]]
    stage = "best" if row["stage"] == "best" else "final" if row["training_status"] == "completed" else "最后存档"
    return f"{stage} · {row['epoch_1based']} · {label}"


def counts_purity(rows):
    limits = (0.5, 0.75, 0.9, 1.0)
    values = [float(row["purity"]) for row in rows]
    counts = Counter(np.searchsorted(limits, values, side="right"))
    return len(rows), float(np.mean(values)), float(np.median(values)), [counts[i] for i in range(5)]


def render(results, target):
    results = Path(results)
    archive = {v: {(r["group"], r["stage"]): r for r in csv_rows(results / v / "d3_checkpoints.csv")} for v in VERSIONS}
    d2 = {v: csv_rows(results / v / "d2_image_accuracy.csv") for v in VERSIONS}
    d1 = {v: csv_rows(results / v / "d1_decomposition.csv") for v in VERSIONS}
    all_stages = {
        v: {(r["feature_stage"], r["variant"]): r for r in csv_rows(results / v / "d3_feature_stage.csv")}
        for v in VERSIONS
    }
    agreement = []
    for v in VERSIONS:
        base0 = next(r for r in d2[v] if r["variant"] == "B0")
        for stage in STAGES:
            base, merge = archive[v]["base", stage], archive[v]["merge", stage]
            actual = val(merge, "test_r1") - val(base, "test_r1")
            comparable = stage == "best" or merge["epoch_1based"] == base["epoch_1based"]
            finish = f"{base['epoch_1based']} / {merge['epoch_1based']}"

            def add(feature, scope, values, reference):
                changes = {k: delta(values, reference, k) for k in METRICS}
                agrees = matching_names(changes, actual, METRICS) if comparable else []
                agreement.append(dict(dataset=v, reference=stage, checkpoint_epochs=finish,
                                      features=feature, scope=scope, test_r1_delta_pp=actual,
                                      **{f"{k}_delta_pp": value for k, value in changes.items()},
                                      comparable=comparable, agreeing_metrics=" / ".join(METRICS[k] for k in agrees)))

            if stage == "best":
                for scope in ("association", "training"):
                    m0 = next(r for r in d2[v] if r["variant"] == "B1" and r["mapping_scope"] == scope)
                    add("F0", scope, m0, base0)
            add("各组已保存权重", "training", merge, base)
            changes = {
                "precision": delta(merge, base, "association_precision"),
                "image_accuracy": delta(merge, base, "association_image_accuracy"),
            }
            agrees = matching_names(changes, actual, changes) if comparable else []
            agreement.append(dict(dataset=v, reference=stage, checkpoint_epochs=finish,
                                  features="各组已保存权重", scope="association", test_r1_delta_pp=actual,
                                  **{f"{k}_delta_pp": changes.get(k) for k in METRICS},
                                  comparable=comparable, agreeing_metrics=" / ".join(METRICS[k] for k in agrees)))
    write_csv(results / "directional_agreement.csv", agreement)

    lines = [
        "# fm_probe 离线指标校准", "",
        "基于 `e527835`。在昊哥服务器的 `pclhd` 环境中单卡串行提取已保存权重的 train 特征。"
        "所有重新计算的关联均调用方案 A 的聚类和匹配，Jaccard + DBSCAN 的 eps 固定为 0.6，"
        "min_samples=4。GT 只用于统计。",
        "", "## D1. F0 第 0 轮错配来源", "",
        "在两向映射合并得到的唯一空地对上计数。错误分为地面簇没有可用的同多数 ID（a）"
        "和地面存在对应多数 ID 但分配错误（b）。空中多数 ID 并列的错误计入（a）。"
        "占比以错误对数为分母。上限是对固定匹配总数逐对纠正（b）的结果。",
        "",
    ]
    lines += table(
        ("数据集", "基准", "正确/总对", "错误对", "a 数量 / 占错配", "b 数量 / 占错配",
         "当前 precision", "逐对上限"),
        ((v, row["benchmark"], f"{row['correct']}/{row['pairs']}", row["errors"],
          f"{row['cluster_cause']} / {pct(val(row, 'cluster_share'))}",
          f"{row['match_cause']} / {pct(val(row, 'match_share'))}",
          pct(val(row, "precision")), pct(val(row, "upper_bound"))) for v in VERSIONS for row in d1[v]),
    )
    lines += [
        "逐对上限没有施加匈牙利的匹配容量约束。地面簇纯度按最大 ID 频数除以簇大小计算。",
        "", "### 地面簇纯度分布", "",
    ]
    purity = []
    for v in VERSIONS:
        ground = [r for r in csv_rows(results / v / "d1_ground_clusters.csv") if r["benchmark"] == "B0"]
        n, mean, median, counts = counts_purity(ground)
        purity.append((v, n, pct(mean), pct(median), *counts))
    lines += table(("数据集", "簇数", "平均纯度", "中位纯度", "<50%", "50%–<75%", "75%–<90%",
                    "90%–<100%", "100%"), purity)
    lines += [
        "### 地面簇大小与匹配正确率", "",
        "按地面簇图片数的四分位点分组，边界值归入较小一档。正确率按该档簇涉及的唯一匹配对数计算。"
        "B0 与 B1 使用同一组地面簇。",
        "",
    ]
    lines += table(
        ("数据集", "基准", "簇大小分组", "Q1/Q2/Q3", "簇数", "有匹配的簇数", "平均纯度", "正确/总对", "precision"),
        ((v, r["benchmark"], r["band"], "/".join(r[key] for key in ("q1", "q2", "q3")),
          r["clusters"], r["matched_ground_clusters"], pct(val(r, "purity_mean")),
          f"{r['correct_pairs']}/{r['pairs']}", pct(val(r, "precision")))
         for v in VERSIONS for r in csv_rows(results / v / "d1_ground_size.csv")),
    )
    lines += [
        "## D2. 逐图片 GT 标签正确率", "",
        "分别使用 PGM 的空→地和地→空方向映射。每张图与目标簇唯一多数 ID 相同才计正确。"
        "主指标以该方向全部训练图片为分母，离群或未获映射的图片仍在分母内。"
        "综合指标合并两个方向的正确图片数和分母。另列已匹配图片口径及图片覆盖率。"
        "「关联组」沿用 C1 的组级配对，「训练展开」将 B1 的组映射还原到原空中碎片，用于 D3 对照。",
        "",
    ]
    scopes = {"association": "关联组", "training": "训练展开"}
    lines += table(
        ("数据集", "变体", "口径", "簇 precision", "空→地图片", "地→空图片", "图片综合", "已匹配图片正确率", "图片覆盖率"),
        ((v, r["variant"], scopes[r["mapping_scope"]], *(pct(val(r, key)) for key in
          ("precision", "aerial_image_accuracy", "ground_image_accuracy", "image_accuracy",
           "matched_image_accuracy", "image_coverage"))) for v in VERSIONS for r in d2[v]),
    )

    lines += [
        "## D3. checkpoint 对照", "",
        "测试 Rank‑1 从保存轮次的训练日志读取。v1 使用 G2A，v2 使用 C2A，均为各自训练的选 best 方向。"
        "v2 的四方向平均仅作补充。离线聚类从 checkpoint 保存的 EMA state_dict 提特征，"
        "因此表中的关联是从已保存权重重新计算的。合并组主列使用原训练代码按空中碎片展开后的方向映射，"
        "附列保留按匹配组计的指标。置信度组调用原训练代码的 margin 排序和保留比例，"
        "保留比例取该 checkpoint 对应训练轮次。",
        "",
    ]
    lines += table(
        ("数据集", "组别", "权重 · 轮次 · 状态", "簇 precision", "图片综合", "空→地图片", "地→空图片",
         "合并组口径 P / 图", "测试 R1", "v2 四向均值"),
        ((v, NAMES[g], checkpoint_status(row), *(pct(val(row, k)) for k in METRICS),
          f"{pct(val(row, 'association_precision'))} / {pct(val(row, 'association_image_accuracy'))}" if g == "merge" else "—",
          f"{val(row, 'test_r1'):.2f}%", f"{val(row, 'mean_4dir_r1'):.2f}%" if val(row, "mean_4dir_r1") is not None else "—")
         for v in VERSIONS for g in GROUPS for stage in STAGES for row in (archive[v][g, stage],)),
    )
    lines += [
        "v1 置信度与 v2 合并使用中断前最后一次写入的 checkpoint，轮次见表。v2 置信度使用"
        "现存的一轮 smoke，best 与最后存档指同一轮。它只展示离线指标与 R1 的计算结果，"
        "正式组间结论只用归档的基线和仅合并组。完整路径、SHA‑256、日志和置信度保留比例见各数据集的 `d3_checkpoints.csv`。",
        "", "### 权重与日志位置", "",
    ]
    example = Path(archive["v1"]["base", "best"]["checkpoint"])
    scheme = next(parent for parent in example.parents if parent.name == "runs").parent
    lines += [
        f"方案 A 归档根目录为 `{scheme}`。各行权重文件名依次为 `model_best.pth.tar`"
        " 和 `checkpoint.pth.tar`，同次训练日志为该组根目录的 `train.log`。", "",
    ]
    lines += table(
        ("数据集", "组别", "权重目录（相对归档根目录）"),
        ((v, NAMES[g], f"`{Path(archive[v][g, 'best']['checkpoint']).parent.relative_to(scheme)}`")
         for v in VERSIONS for g in GROUPS),
    )
    lines += [
        "### 基线 final 特征上的重跑", "",
        "每列为相对此阶段同基准控制组的增益，单位为百分点。B1 用 B0 作控制。"
        "I1b、I2、I3 用各自行注明的 B0 或 B1 作控制。I2 为仅降分辨率，I3 为 β=0.1。",
        "",
    ]
    extra = []
    for v in VERSIONS:
        stages = all_stages[v]
        for name in VARIANTS:
            control = "B0" if name in ("B0", "B1") else name.split(" / ")[-1]
            f0, final = (stages[stage, name] for stage in ("F0", "base_final"))
            f0_ctrl, final_ctrl = (stages[stage, control] for stage in ("F0", "base_final"))
            p0, p1 = delta(f0, f0_ctrl, "precision"), delta(final, final_ctrl, "precision")
            a0, a1 = delta(f0, f0_ctrl, "image_accuracy"), delta(final, final_ctrl, "image_accuracy")
            extra.append((v, name, pct(val(f0, "precision")), pct(val(final, "precision")),
                          pct(val(f0, "image_accuracy")), pct(val(final, "image_accuracy")),
                          f"{pp(p0)} → {pp(p1)}", f"{pp(a0)} → {pp(a1)}"))
    lines += table(
        ("数据集", "变体", "F0 簇 P", "final 簇 P", "F0 图片综合", "final 图片综合",
         "簇 Δ F0→final", "图片 Δ F0→final"), extra,
    )

    lines += [
        "## 合并方向与已存训练结果的对照", "",
        "差值均为「仅合并−基线」，单位为百分点。F0 使用同一个 Stage‑1 特征对照两种映射，"
        "参照已存的 best 测试 R1。各组 checkpoint 对照分别提取两组自己的权重。"
        "方向按原始差值符号核对。等轮次 final 单独比较，异轮次只列描述值。",
        "",
    ]
    lines += table(
        ("数据集", "测试参照", "基线/合并轮次", "离线特征", "口径", "测试 R1 Δ",
         "簇 P Δ", "图片综合 Δ", "空→地 Δ", "地→空 Δ", "同方向"),
        ((r["dataset"], r["reference"], r["checkpoint_epochs"], r["features"], scopes[r["scope"]],
          pp(r["test_r1_delta_pp"]), *(pp(r[f"{key}_delta_pp"]) for key in METRICS),
          ("仅描述，轮次不同" if not r["comparable"] else r["agreeing_metrics"] or "无")) for r in agreement),
    )
    for v in VERSIONS:
        best = [r for r in agreement if r["dataset"] == v and r["reference"] == "best"]
        primary = [r for r in best if r["scope"] == "training"]
        p0, trained = primary
        endpoints = [r for r in agreement if r["dataset"] == v and r["reference"] == "final" and r["scope"] == "training"]
        last = endpoints[0]
        lines += [
            f"- **{v}。** best 测试 Rank‑1 差 {pp(trained['test_r1_delta_pp'])}。训练展开口径下，"
            f"F0 同方向指标为 {p0['agreeing_metrics'] or '无'}，各组 best 特征为 {trained['agreeing_metrics'] or '无'}。"
            + (f"同轮 final 的测试差为 {pp(last['test_r1_delta_pp'])}，"
               f"同方向指标为 {last['agreeing_metrics'] or '无'}。"
               if last["comparable"] else "两组最后存档轮次不同。"),
        ]
    for v in VERSIONS:
        meta = json.loads((results / v / "metadata.json").read_text(encoding="utf-8"))
        same = meta["same_epoch_test"]
        if archive[v]["base", "final"]["epoch_1based"] != archive[v]["merge", "final"]["epoch_1based"]:
            rank = same["test_rank1"]
            lines += [
                f"- {v} 最晚共同日志轮次为第 {same['epoch']} 轮，{same['protocol']} Rank‑1 "
                f"从基线 {rank['base']:.2f}% 到仅合并 {rank['merge']:.2f}%"
                f"（{rank['merge'] - rank['base']:+.2f} 个百分点）。"
                "两组缺少该共同轮次的配套存档，离线指标表仍按实际保存轮次解读。",
            ]
    lines += [
        "", "这些方向只刻画已存 seed 1 权重。v2 合并只观察到中断前的 best 与最后存档，"
        "v1 best 的细小差值也应结合方案 A 原先的 0.5 个百分点持平区间解读。",
        "", "## 重跑", "",
        "```bash",
        "cd /root/autodl-tmp/wjj/fm-probe-runtime/fm_probe/calib",
        "w=/root/autodl-tmp/wjj",
        "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$w/fm-probe-runtime/mirror-deps " + chr(92),
        "    $w/envs/pclhd/bin/python -B run_calib.py --dataset both",
        "```", "",
    ]
    Path(target).write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved: {target}", flush=True)
