"""Report D4 rank distributions, retrieval coverage, and soft-label mass."""
from pathlib import Path

from calib_inputs import VERSIONS
from rank_probe import KS, SOFT_KS, TEMPERATURES, RANK_BINS
from run_probe import csv_rows

STAGES = {"F0": "第 0 轮 F0", "base_final": "基线 final"}
BENCHMARKS = ("B0", "B1")


def number(row, name):
    value = row[name]
    return float(value) if value else None


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def cell(row, key):
    return percent(number(row, key))


def table(headers, body):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in body),
        "",
    ]


def render(results, destination):
    results = Path(results)
    summaries, rank_bins, topk, soft = {}, {}, {}, {}
    for version in VERSIONS:
        path = results / version
        for row in csv_rows(path / "summary.csv"):
            summaries[version, row["feature_stage"], row["benchmark"]] = row
        for row in csv_rows(path / "b_rank_bins.csv"):
            rank_bins[version, row["feature_stage"], row["benchmark"], row["rank_bin"]] = row
        for row in csv_rows(path / "topk.csv"):
            topk[version, row["feature_stage"], row["benchmark"], int(row["k"])] = row
        for row in csv_rows(path / "soft.csv"):
            soft[version, row["feature_stage"], row["benchmark"], int(row["k"]), float(row["temperature"])] = row
    cases = [(v, stage, bench) for stage in STAGES for v in VERSIONS for bench in BENCHMARKS
             if (v, stage, bench) in summaries]

    def row_heading(case):
        v, stage, bench = case
        return v, STAGES[stage], bench

    lines = [
        "# D4 正确地面簇的排名分布", "",
        "基于 `57992f7`。复用第 0 轮 F0 和已有的基线 final 特征、聚类缓存及青峥版重复匈牙利匹配。"
        "B1 的空中单位是仅供关联的 single-link 合并组，τ=0.7。排序使用各自空中原型对地面原型的余弦相似度。"
        "分数并列时按地面簇编号升序。GT 只在排序完成后用于检查候选身份。",
        "", "## 1. 匹配型错配中的正确簇排名", "",
        "沿用 D1 双向映射并集中的 (b) 型错配。一个空中簇或组涉及多条错配时只计一次。"
        "正确地面簇有多个时取最靠前的名次。百分比分母是至少参与一条 (b) 型错配的空中簇或组。"
        "只由反向映射产生的错配也计入，额外列出第 1 名。",
        "",
    ]
    lines += table(
        ("数据集", "特征", "基准", "(b) 对数", "(b) 空中簇数", "仅反向错配簇", *RANK_BINS),
        ((*row_heading(case), summaries[case]["b_error_pairs"], summaries[case]["b_error_clusters"],
          summaries[case]["b_reverse_only_clusters"],
          *(cell(rank_bins[(*case, name)], "share") for name in RANK_BINS)) for case in cases),
    )

    lines += [
        "## 2. Top-k 正确簇覆盖率", "",
        "每格为 **按簇 / 按图片**。按簇以全部非离群空中簇或组为分母，"
        "命中指候选至少一个地面簇的唯一多数 ID 与空中簇或组的唯一多数 ID 一致。"
        "按图片以全部空中训练图为分母，用各图自己的 GT 在所属簇的同一候选列表上检查，"
        "离群图计未命中。",
        "",
    ]
    lines += table(
        ("数据集", "特征", "基准", *(f"Top-{k}" for k in KS)),
        ((*row_heading(case), *(
            f"{cell(topk[(*case, k)], 'cluster_coverage')} / {cell(topk[(*case, k)], 'image_coverage')}"
            for k in KS)) for case in cases),
    )
    lines += [
        "下表另列按空中簇大小加权的覆盖率。它保留簇多数 ID 作为命中条件，以有簇的空中图片为分母。"
        "CSV 同时提供计入离群图的版本。",
        "",
    ]
    lines += table(
        ("数据集", "特征", "基准", *(f"Top-{k}" for k in KS)),
        ((*row_heading(case), *(cell(topk[(*case, k)], "size_weighted_coverage") for k in KS)) for case in cases),
    )

    lines += [
        "## 3. 软标签纯度与硬匹配", "",
        "在前 k 个候选内对余弦相似度除以 T 后做 softmax，累加所有正确候选的权重。"
        "表中是各空中簇等权平均，找不到正确簇的空中簇或组贡献 0。"
        "同分母的硬匹配为 PGM 空→地方向正确簇数除以全部空中簇数。"
        "另列使用双向唯一匹配对为分母的 C1 precision。"
        "CSV 提供按每图 GT 计算的软权重纯度和 D2 空→地硬正确率。",
        "",
    ]
    configs = [(k, t) for k in SOFT_KS for t in TEMPERATURES]
    lines += table(
        ("数据集", "特征", "基准", "硬 空→地", "硬 C1", *(f"k={k}, T={t:g}" for k, t in configs)),
        ((*row_heading(case), cell(summaries[case], "hard_aerial_cluster_accuracy"),
          cell(summaries[case], "hard_c1_precision"),
          *(cell(soft[(*case, k, t)], "cluster_correct_mass") for k, t in configs)) for case in cases),
    )

    for v in VERSIONS:
        controls = [(v, "F0", bench) for bench in BENCHMARKS if (v, "F0", bench) in summaries]
        comparison = []
        for case in controls:
            best = max((soft[(*case, k, t)] for k, t in configs),
                       key=lambda row: number(row, "cluster_correct_mass"))
            comparison.append(
                f"{case[-1]} 的最高软纯度为 {cell(best, 'cluster_correct_mass')}"
                f"（k={best['k']}, T={best['temperature']}），硬空→地为 "
                f"{cell(summaries[case], 'hard_aerial_cluster_accuracy')}"
            )
        if comparison:
            lines.append(f"- {v} 第 0 轮。{'。'.join(comparison)}。")
    lines.append("")

    pairs = [(v, bench) for v in VERSIONS for bench in BENCHMARKS if (v, "base_final", bench) in summaries]
    lines += [
        "## 4. 第 0 轮与基线 final 对照", "",
        "有正确候选的簇占比反映地面簇是否还存在同多数 ID。条件 Top-5 只在这些可达簇内衡量排序。"
        "final 上重新聚类，两阶段的簇或组可能不同，以下对照均为总体统计。",
        "",
    ]
    if pairs:
        body = []
        for version, bench in pairs:
            before, after = ((version, stage, bench) for stage in STAGES)

            def change(source, field):
                return f"{cell(source[before], field)} → {cell(source[after], field)}"

            s5 = {x: topk[(*x, 5)] for x in (before, after)}
            s10 = {x: topk[(*x, 10)] for x in (before, after)}
            counts = f"{summaries[before]['aerial_clusters']} → {summaries[after]['aerial_clusters']}"
            body.append((version, bench, counts, change(summaries, "eligible_cluster_share"),
                         change(s5, "cluster_coverage"), change(s5, "eligible_cluster_coverage"),
                         change(s10, "image_coverage")))
        lines += table(
            ("数据集", "基准", "空中簇数", "有正确候选的簇", "Top-5 按簇", "条件 Top-5", "Top-10 按图"), body,
        )
        for v in VERSIONS:
            compared = [bench for version, bench in pairs if version == v]
            detail = []
            for bench in compared:
                first = topk[v, "F0", bench, 5]
                last = topk[v, "base_final", bench, 5]
                a, b = (number(row, "eligible_cluster_coverage") for row in (first, last))
                conditional = f"条件 Top-5 {percent(a)}→{percent(b)}" if b is not None else "final 无可达空中簇"
                image_0, image_f = (topk[v, stage, bench, 10] for stage in STAGES)
                detail.append(f"{bench} {conditional}，按图 Top-10 "
                              f"{cell(image_0, 'image_coverage')}→{cell(image_f, 'image_coverage')}")
            if detail:
                lines.append(f"- {v}。{'。'.join(detail)}。")
        collapsed = [v for v, bench in pairs if bench == "B1" and int(summaries[v, "base_final", bench]["aerial_clusters"]) == 1]
        if collapsed:
            lines.append(f"- {'、'.join(collapsed)} 的 final 在 B1 下均只有一个空中组。"
                         "此时簇级排名占比由单个组决定，按图覆盖率仍分别检查每张图自己的身份。")
    else:
        lines.append("两套数据均缺少基线 final 存档，表中保留第 0 轮结果。")
    unavailable = [v for v in VERSIONS if all((v, bench) not in pairs for bench in BENCHMARKS)]
    if unavailable and pairs:
        lines.append(f"- {'、'.join(unavailable)} 缺少基线 final 存档，只能对照第 0 轮。")

    lines += [
        "", "结果明细见 `results/rank/`。每条 (b) 明细只含空中簇编号、排名、簇大小和错配数。",
        "", "## 重跑", "",
        "```bash",
        "cd /root/autodl-tmp/wjj/fm-probe-runtime/fm_probe/calib",
        "w=/root/autodl-tmp/wjj",
        "CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$w/fm-probe-runtime/mirror-deps " + chr(92),
        "    $w/envs/pclhd/bin/python -B rank_probe.py --dataset both",
        "```", "",
    ]
    Path(destination).write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved: {destination}", flush=True)
