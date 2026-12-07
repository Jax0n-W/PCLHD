"""Summarize both datasets with a common hyperparameter per idea."""
from fractions import Fraction
import json
from pathlib import Path

from run_ideas import BENCHMARKS, SPECS
from run_probe import csv_rows, write_csv

VERSIONS = ("v1", "v2")
FAMILIES = {"I1": ("I1a", "I1b", "I1c"), "I2": ("I2",), "I3": ("I3",)}
LABELS = {
    "I1a": "I1a 实例 top-k 均值",
    "I1b": "I1b 双向近邻投票",
    "I1c": "I1c Sinkhorn",
    "I2": "I2 分辨率对齐",
    "I3": "I3 前景 HSV",
}


def precision(row):
    return Fraction(int(row["correct_pairs"]), int(row["pairs"]))


def header(cells):
    return ["| " + " | ".join(cells) + " |", "| " + " | ".join("---" for _ in cells) + " |"]


def tablerow(entries):
    return "| " + " | ".join(map(str, entries)) + " |"


def render(results, path):
    results = Path(results)
    records = {}
    for version in VERSIONS:
        for row in csv_rows(results / version / "association.csv"):
            key = (version, row["benchmark"], row["idea"], row["variant"])
            if key in records:
                raise ValueError(f"Duplicate result {key}")
            records[key] = row
    if len(records) != len(VERSIONS) * len(BENCHMARKS) * (len(SPECS) + 1):
        raise ValueError("Incomplete experimental table")
    base_specs = {"B0": "F0", "B1": "F0 + single-link τ=0.7"}
    cells = [(version, bench) for version in VERSIONS for bench in BENCHMARKS]
    bases = {(v, b): records[v, b, "baseline", base_specs[b]] for v, b in cells}

    def changes(spec, bench):
        deltas = []
        for version in VERSIONS:
            result, base = records[(version, bench, *spec)], bases[version, bench]
            deltas.append((precision(result) - precision(base),
                           int(result["correct_pairs"]) - int(base["correct_pairs"])))
        return deltas

    def passes(spec, bench):
        return all(delta >= Fraction(3, 100) and count >= 0 for delta, count in changes(spec, bench))

    def preference(spec, bench):
        deltas = changes(spec, bench)
        return min(d for d, _ in deltas), min(c for _, c in deltas), sum(d for d, _ in deltas)

    decisions = []
    for family, included in FAMILIES.items():
        suite = [spec for spec in SPECS if spec[0] in included]
        live = [spec for spec in suite if passes(spec, "B1")]
        b0_only = [spec for spec in suite if passes(spec, "B0")]
        if live:
            decision, benchmark, candidates = "值得做成模块", "B1", live
        elif b0_only:
            decision, benchmark, candidates = "与合并重叠", "B0", b0_only
        else:
            decision, benchmark, candidates = "不建议继续", "B1", suite
        chosen = max(candidates, key=lambda spec: preference(spec, benchmark))
        deltas = {(v, b): change for b in BENCHMARKS for v, change in zip(VERSIONS, changes(chosen, b))}
        decisions.append(dict(
            idea=family, decision=decision, selected_idea=chosen[0], variant=chosen[1],
            **{f"{v}_{b}_precision_delta_pp": float(deltas[v, b][0]) * 100 for v, b in cells},
            **{f"{v}_{b}_correct_pair_delta": deltas[v, b][1] for v, b in cells},
        ))
    write_csv(results / "decisions.csv", decisions)

    def cell(row):
        return f"{float(row['precision']):.2%} / {float(row['coverage']):.2%} / {row['correct_pairs']}/{row['pairs']}"

    lines = [
        "# 固定 F0 簇的跨视角关联想法验证", "",
        "基于 `fm-probe` 的 `c2efd6d`。在昊哥服务器的 `pclhd` 环境中使用一张 RTX 4090，"
        "依次处理 v1 和 v2 的 train 集。",
        "", "## 关联结果总表", "",
        "每格依次为 **precision / coverage / 正确对数/总对数**。"
        "coverage 分母是两视角共有身份数，v1 为 157，v2 为 590。",
        "",
        *header(("想法 / 变体", "v1 B0", "v1 B1", "v2 B0", "v2 B1")),
        tablerow(("B0 / B1 基准", *(cell(bases[key]) for key in cells))),
    ]
    for spec in SPECS:
        lines.append(tablerow((f"{LABELS[spec[0]]} · {spec[1]}",
                               *(cell(records[(v, b, *spec)]) for v, b in cells))))
    lines += [
        tablerow(("I4 按相机标准化", *("跳过" for _ in cells))),
        tablerow(("I5 时序可行性", *("见诊断" for _ in cells))),
        "", "## 判定", "",
        "同一变体及超参数同时用于两个数据集。B1 上两套数据都提升至少 3 个百分点，"
        "且正确匹配对数均不减少，判为「值得做成模块」。同一条件只在 B0 成立时，"
        "判为「与合并重叠」。其余为「不建议继续」。配置由 GT 评估选出，数字是上限参考。",
        "",
        *header(("想法", "判定", "共享变体", "v1 B0 Δ", "v1 B1 Δ", "v2 B0 Δ", "v2 B1 Δ")),
    ]
    for row in decisions:
        delta = [f"{row[f'{v}_{b}_precision_delta_pp']:+.2f} pp / {row[f'{v}_{b}_correct_pair_delta']:+d} 对"
                 for v, b in cells]
        lines.append(tablerow((row["idea"], row["decision"],
                               f"{row['selected_idea']} {row['variant']}", *delta)))
    lines += [
        "", "有合格的 B1 变体时优先列该变体。只有 B0 达标时列 B0 的合格变体。其余列 B1 上"
        "使两个数据集较小的 precision 增益最大的变体，同分比较正确对净变化再比较总增益。",
        "", "## 实验口径", "",
        "- B0 调用上一版的 F0 缓存、方案 A 训练集 loader、聚类和青峥版 PGM。"
        "两套数据均复现 c2efd6d 的正确对数、匹配对数和共有身份数。",
        "- B1 直接调用主线 `94c57d6` 的 `merge_aerial_clusters`，threshold 模式 single-link τ=0.7。"
        "合并只用于形成匹配时的空中组。C1 在实际参与匹配的空中组对地面簇上计数，"
        "原始 F0 标签用于记录碎片与 I5 对照。B0 和 B1 均按两个簇或组的唯一最高频 GT 身份是否相同计正确。",
        "- I1a 在候选簇成员之间用 L2 归一化实例余弦取 top-k 均值，成员对少于 k 时取全部。"
        "I1b 合计两个方向的 kNN 边，除以 10×两簇实例总数。近邻搜索覆盖所有训练实例，"
        "至少一个端点是离群点的边不计票。I1c 的两边为均匀边际，代价 1−余弦，"
        "只对每个空中簇或组的 F0 原型 top-20 地面簇计算 OT，其余保留原型余弦。",
        "- I2 从空中图像逐图读取宽、高并分别取中位数。地面图经双三次缩放到该尺寸，"
        "再调用方案 A 的原变换缩放至 288×144，并复用 F0 BN 状态和水平翻转融合。聚类缓存来自原图。",
        "- I3 读取模块 1 同源的 SCHP 二值 mask。以非空前景纵向外包框的中点分上下半身，"
        "各算联合 HSV 直方图，形状为 16×4×4，分别 L1 归一化后拼接。空半身用零向量，"
        "交集总值域为 [0,2]。",
        "- I4 跳过。公开原始格式用独立 A 字段记高度，C 字段记实体相机。当前方案 A 视图"
        "把它们拼成 C00/C10/C20、C03/C13/C23 等编号，例如 A2C3 对应 C23。"
        "这两套视图的 loader 相机 ID 都含高度。"
        " [AG-ReID.v1 文件名说明](https://github.com/huynguyen792/AG-ReID#annotations)"
        " [AG-ReID.v2 文件名说明](https://github.com/huynguyen792/AG-ReID.v2#image-annotations)",
        "",
        *header(("数据集", "空中关联组 B0→B1", "空中原图中位数 (宽×高)", "SCHP 空中/地面覆盖",
                 "I1c B0/B1 最大行边际残差", "测量耗时")),
    ]
    for v in VERSIONS:
        meta = json.loads((results / v / "metadata.json").read_text(encoding="utf-8"))
        merge = meta["aerial_merge"]
        width, height = meta["median_width_height"]
        counts = [meta["histograms"][side]["mask_count"] for side in ("aerial", "ground")]
        sink = meta["sinkhorn"]
        lines.append(tablerow((v, f"{merge['clusters_before']}→{merge['clusters_after']}", f"{width}×{height}",
                               f"{counts[0]} / {counts[1]}",
                               " / ".join(f"{sink[b]['max_row_l1_residual']:.2g}" for b in BENCHMARKS),
                               f"{meta['seconds']:.1f} 秒")))
    lines += ["", "## I5 时序可行性", "",
              "文件名含 F 帧号和粗粒度 T 时间字段。数据集自带的检索协议、属性与准备记录没有"
              "可独立校验的逐图轨迹 ID。用实体相机 C 的最后一位和 T 建组，枚举满足 "
              "0 < ΔF ≤ N 的无序图像对。生成候选时只读取相机、时间和帧号，"
              "GT 同身份判断在生成候选之后进行。相同相机和粗时间组可能包含多个视频，"
              "因此计数用于可行性诊断。", "",
              "空中碎片对统计的是由至少一条同身份图像链接支持、且两端属于不同非离群簇的去重簇对。",
              "B1 列按合并后的组计数，同组内链接不计。", "",
              *header(("数据集", "视角", "N", "解析图像", "候选图像对", "同 ID 对", "同 ID 比例",
                       "B0 同 ID 跨簇对", "B1 同 ID 跨组对"))]
    temporal = {v: csv_rows(results / v / "temporal.csv") for v in VERSIONS}
    for v, data in temporal.items():
        for row in data:
            ratio = f"{float(row['same_id_ratio']):.2%}" if row["same_id_ratio"] else "—"
            lines.append(tablerow((v, row["view"], row["frame_gap"],
                                   f"{row['parsed_frames']}/{row['images']}", row["candidate_image_pairs"],
                                   row["same_id_image_pairs"], ratio, row["same_id_unique_B0_cluster_pairs"],
                                   row["same_id_unique_B1_cluster_pairs"])))
    lines.append("")
    for v, data in temporal.items():
        row = next(row for row in data if row["view"] == "aerial" and row["frame_gap"] == "10")
        lines.append(
            f"- {v} 空中 N=10 有 {row['candidate_image_pairs']} 对候选和 "
            f"{row['same_id_image_pairs']} 对同 ID 图像，支持 "
            f"{row['same_id_unique_B0_cluster_pairs']} 对 B0 空中碎片及 "
            f"{row['same_id_unique_B1_cluster_pairs']} 对 B1 空中组。"
        )
    lines += [
        "", "## 重跑", "",
        "复用上一版的 F0、聚类缓存与同一份 Scheme A 目录。I2 缓存降分辨率地面特征，I3 缓存直方图。"
        "下列命令在随附的服务器路径中依次执行两套数据，并生成本报告。", "",
        "```bash",
        "cd /root/autodl-tmp/wjj/fm-probe-runtime/fm_probe/ideas",
        "w=/root/autodl-tmp/wjj",
        "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$w/fm-probe-runtime/mirror-deps " + chr(92),
        "    $w/envs/pclhd/bin/python -B run_ideas.py --dataset both",
        "```", "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved: {path}", flush=True)
