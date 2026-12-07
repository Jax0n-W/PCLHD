"""Render the two-dataset probe report and the predeclared decision."""
from fractions import Fraction
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_probe import ALPHAS, BETAS, VERSIONS, csv_rows, joint_inputs, method


def value(row, column):
    raw = row.get(column, "")
    return float(raw) if raw else None


def metric(row, baseline, column, scale=100, places=2):
    observed = value(row, column)
    if observed is None:
        return "—"
    previous = value(baseline, column)
    formatted = f"{observed * scale:.{places}f}"
    if row is baseline or previous is None:
        return formatted
    return f"{formatted} ({(observed - previous) * scale:+.{places}f})"


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def curve(path, c1, baselines, choices):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5), layout="constrained", sharey=True)
    panels = (("F1", "alpha"), ("F2", "alpha"), ("F3", "alpha"), ("F3", "beta"))
    labels = dict(F1="CLIP", F2="DINOv2", F3="CLIP attributes")
    for ax, (kind, family) in zip(axes.flat, panels):
        weights = ALPHAS if family == "alpha" else (0, *BETAS)
        for version, color in zip(VERSIONS, ("#0072b2", "#d55e00")):
            for prep, ls in (("resize", "--"), ("pad", "-")):
                rows = [baselines[version]] + [
                    c1[version][method(kind, prep, family, weight)["method"]] for weight in weights[1:]
                ]
                ax.plot(weights, [100 * value(row, "precision") for row in rows], marker="o",
                        color=color, linestyle=ls, alpha=1 if prep in choices[kind] else 0.52,
                        label=f"{version} · {prep}")
        ax.set_title(labels[kind])
        ax.set_xlabel("α" if family == "alpha" else "β")
        ax.set_xticks(weights)
        ax.grid(axis="y", alpha=.22)
    axes[0, 0].set_ylabel("C1 precision (%)")
    axes[1, 0].set_ylabel("C1 precision (%)")
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="outside upper center", ncol=4, frameon=False)
    fig.savefig(path, dpi=175)
    plt.close(fig)


def report(results, output):
    results, output = Path(results), Path(output)
    for version in VERSIONS:
        for phase in ("screen", "full"):
            if not (results / version / f"{phase}.json").is_file():
                raise RuntimeError(f"{version} {phase} has not completed")
    choices = joint_inputs(results, VERSIONS)
    c1 = {v: {r["method"]: r for r in csv_rows(results / v / "c1.csv")} for v in VERSIONS}
    baselines = {v: c1[v]["F0"] for v in VERSIONS}

    def exact_precision(row):
        return Fraction(int(row["correct_pairs"]), int(row["pairs"]))

    def improvements(name):
        return tuple(exact_precision(c1[v][name]) - exact_precision(baselines[v]) for v in VERSIONS)

    candidates = [
        name for name, row in c1["v1"].items()
        if name != "F0" and row["input"] in choices[row["feature"]]
    ]
    winner = max(candidates, key=lambda name: (min(improvements(name)), sum(improvements(name))))
    gains = improvements(winner)
    if min(gains) >= Fraction(1, 20):
        decision = "值得做成模块"
    elif min(gains) < Fraction(1, 50):
        decision = "不建议继续"
    else:
        decision = "待讨论"
    row = c1["v1"][winner]
    names = dict(F1="CLIP", F2="DINOv2", F3="CLIP 零样本属性")
    preps = dict(resize="直接拉伸", pad="保比例补边")
    fusion = "α" if row["fusion"] == "alpha" else "β"
    summary = (
        f"**{decision}。** 同一配置 {names[row['feature']]}、{preps[row['input']]}、"
        f"{fusion}={float(row['weight']):g} 的 C1 precision 在 "
        + "，在 ".join(
            f"{v} 从 {value(baselines[v], 'precision'):.2%} 到 {value(c1[v][winner], 'precision'):.2%}"
            f"（{float(gain) * 100:+.2f} 个百分点）" for v, gain in zip(VERSIONS, gains)
        ) + "。"
    )
    lines = [
        "# 冻结基础模型的空地簇关联验证", "", "## 结论", "", summary, "",
        "α / β 和输入方式由 train 集 GT 评估结果选出。两个数据集共享同一套参数。"
        "这些数字是上限参考，做成模块时需固定常数或用无监督方法确定。",
        "", "## C1 precision 曲线", "",
        "较深曲线表示由两数据集共同选定的输入。α=0 与 β=0 都表示 F0。",
        "", "![两套数据集的 C1 precision](c1_precision.png)", "",
        "## 协议", "",
        "- 只提取方案 A train 集的冻结特征。F0 使用原 Stage‑2 的 288×144、AGW+GeM、"
        "Stage‑1 checkpoint 的 BN 状态和原图/水平翻转平均。"
        "F1/F2/F3 先统一到 256×128，再拉伸到 224×224 或按比例以模型均值补边到 224×224。",
        "- F1 为投影后 L2 归一化的 CLIP embedding。F2 为 L2 归一化的 DINOv2 CLS。"
        "F3 拼接六组固定英文 prompt 的组内 softmax 概率，计算余弦时做 L2 归一化。"
        "F1/F2 图像前向使用 BF16 autocast，嵌入归一化和属性 softmax 使用 FP32。",
        "- A 对有跨视角同 ID 样本的查询计算余弦 Rank‑1 / mAP。空地 GT 取方案 A loader "
        "relabel 前的原身份字段。训练用的独立重编号、原始数据的日期和高度均不参与关联。",
        "- B 调用方案 A 的 k-reciprocal Jaccard 与 DBSCAN，eps=0.6、min_samples=4、k1/k2=30/6。"
        "v1 使用方案 A 的稠密实现，v2 使用其稀疏重排序。NMI、ARI 和样本加权纯度按非离群点计算。"
        "碎片化以每个 GT ID 在非离群点中出现的不同簇数取平均，全离群身份计 0。",
        "- C1 固定 F0 簇，仅替换原版 PGM 的原型相似度矩阵。C2 用同一特征做聚类与匹配。"
        "融合特征拼接分别归一化的两个分块，以 √(1−α) 和 √α 加权。β 组取 α=β/(1+β) 建立融合特征。",
        "- 关联调用青峥版重复匈牙利 PGM。双向映射合并成互异的空地簇对。"
        "两个簇的唯一最高频 GT 一致即正确，最高频并列计错。覆盖率分子是正确匹配对数，"
        "可由多对匹配覆盖同一 ID，因此同时报告去重 ID 覆盖率。",
        "- D 的 AUC 使用全部跨视角同 ID 图像对，另从异 ID 空地对均匀有放回抽取 10 倍数量，seed=0。"
        "属性 GT 只用 MAT 文件 train 表计算分类准确率。上下装颜色和袖长无对应标注字段。"
        "属性 AUC 和属性准确率没有对应的 F0 数值。",
        "- 每个特征的输入方式先按相同输入下 α=1 的两数据集 C1 precision 均值选择。"
        "再从已选输入的 α / β 配置中最大化两个数据集较小的提升，并用平均提升打破平局。"
        "结果表包含两种输入的全部 C1，比对所用的 F0 行同时代表 α=0。",
        "", "## 运行记录", "",
    ]
    lines += table(
        ("特征", "模型 / 特征来源", "锁定版本", "C2 输入"),
        (
            ("F0", "PCLHD AGW+GeM", "见下方 checkpoint SHA-256", "方案 A 288×144"),
            ("F1", "[OpenAI CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16)",
             "57c216476eefef5ab752ec549e440a49ae4ae5f3", ", ".join(choices["F1"])),
            ("F2", "[Meta DINOv2 ViT-B/14](https://huggingface.co/facebook/dinov2-base)",
             "f9e44c814b77203eaa57a6bdbbd535f21ede1415", ", ".join(choices["F2"])),
            ("F3", "F1 + 固定 prompt", "与 F1 同权重，prompt 见 screen.json", ", ".join(choices["F3"])),
        ),
    )
    for v in VERSIONS:
        path = results / v
        screen = json.loads((path / "screen.json").read_text(encoding="utf-8"))
        full = json.loads((path / "full.json").read_text(encoding="utf-8"))
        lines += [
            f"- {v} 在昊哥 4090 AutoDL 上使用 `{screen['python']}` 和 PyTorch {screen['torch']}，"
            f"CUDA 可见设备 {screen['cuda_visible_devices']}。空中 {screen['train_counts']['aerial']:,} 张，"
            f"地面 {screen['train_counts']['ground']:,} 张。A/B/C1/D 用时 {screen['seconds'] / 60:.2f} 分钟，"
            f"C2 用时 {full['seconds'] / 60:.2f} 分钟。",
            f"  - 基线 `{screen['baseline']}`，commit `{screen['baseline_revision']}`。",
            f"  - train 视图 `{screen['train_view']}`。",
            f"  - F0 权重 `{screen['checkpoint']}`，SHA-256 `{screen['checkpoint_sha256']}`。",
        ]
    historical_counts = {"v1": {"aerial": 262, "ground": 114}, "v2": {"aerial": 732, "ground": 1015}}
    measured_counts = {
        v: {row["view"]: int(row["clusters"]) for row in csv_rows(results / v / "clustering.csv")
            if row["feature"] == "F0"}
        for v in VERSIONS
    }
    if measured_counts == historical_counts:
        lines += [
            "- F0 复核。v1 得到空中 262 簇、地面 114 簇，"
            "v2 得到空中 732 簇、地面 1,015 簇，均与对应的方案 A seed 1 基线日志第 0 轮一致。",
        ]
    execution = results / "execution.json"
    if execution.is_file():
        wall = json.loads(execution.read_text(encoding="utf-8"))
        lines += [
            f"- 实际计算窗口（含 F0 预缓存）为 {wall['started']} 至 {wall['ended']}，"
            f"总墙钟时间 {wall['seconds'] / 60:.2f} 分钟。"
            "上面的 A/B/C1/D 分段时间从读取已缓存的 F0 开始计算。",
        ]
    lines += [
        "", "默认服务器路径下使用以下命令顺序运行 v1/v2，并重建本报告。"
        "可通过 `--dataset v1` 或 `--dataset v2` 单独执行。", "",
        "```bash",
        "cd /root/autodl-tmp/wjj/fm-probe-runtime/fm_probe",
        "w=/root/autodl-tmp/wjj",
        "PYTHONPATH=$w/fm-probe-runtime/mirror-deps CUDA_VISIBLE_DEVICES=0 \u005c",
        "  $w/envs/pclhd/bin/python -B run_probe.py --dataset both",
        "```", "",
        "下表的括号是相对同一数据集、同一方向或视角 F0 的差值。百分数差值用百分点，"
        "ARI、NMI、AUC 和簇数相关指标使用原单位。",
        "",
    ]

    for v in VERSIONS:
        path = results / v
        lines += [f"## AG‑ReID.{v}", "", "### A. 零样本跨视角检索", ""]
        rows = csv_rows(path / "retrieval.csv")
        ref = {r["direction"]: r for r in rows if r["feature"] == "F0"}
        lines += table(
            ("特征", "输入", "方向", "有效查询数", "Rank-1 %", "mAP %"),
            ((r["feature"], r["input"], r["direction"], r["eligible_queries"],
              *(metric(r, ref[r["direction"]], key) for key in ("rank1", "mAP"))) for r in rows),
        )
        lines += ["### B. 视角内聚类", ""]
        rows = csv_rows(path / "clustering.csv")
        ref = {r["view"]: r for r in rows if r["feature"] == "F0"}
        lines += table(
            ("特征", "输入", "视角", "簇数", "离群点 %", "NMI", "ARI", "纯度 %", "每 ID 簇数"),
            ((r["feature"], r["input"], r["view"],
              *(metric(r, ref[r["view"]], key, scale, places) for key, scale, places in (
                  ("clusters", 1, 0), ("outlier_ratio", 100, 2), ("nmi", 1, 4),
                  ("ari", 1, 4), ("purity", 100, 2), ("clusters_per_identity", 1, 3),
              ))) for r in rows),
        )
        for phase, heading in (("c1", "C1. 固定 F0 簇"), ("c2", "C2. 聚类和匹配均替换")):
            lines += [f"### {heading}", ""]
            rows = csv_rows(path / f"{phase}.csv")
            ref = rows[0]
            lines += table(
                ("配置", "匹配对", "正确对", "Precision %", "覆盖率 %", "去重覆盖率 %"),
                ((r["method"], *(metric(r, ref, key, 1, 0) for key in ("pairs", "correct_pairs")),
                  *(metric(r, ref, key) for key in ("precision", "coverage", "unique_coverage")))
                 for r in rows),
            )
        lines += ["### C1. 最佳共享配置的簇分组", ""]
        rows = [r for r in csv_rows(path / "c1_strata.csv") if r["method"] in ("F0", winner)]
        ref = {r["group"]: r for r in rows if r["method"] == "F0"}
        lines += [
            f"按 F0 空中簇中位数 {rows[0]['aerial_median_size']} 张分大小簇。"
            "小簇不超过中位数，碎片多指簇主导身份出现在多个 F0 空中簇中。", "",
        ]
        lines += table(
            ("配置", "组", "匹配对", "正确对", "Precision %"),
            ((r["method"], r["group"],
              *(metric(r, ref[r["group"]], key, 1, 0) for key in ("pairs", "correct_pairs")),
              metric(r, ref[r["group"]], "precision")) for r in rows),
        )
        if decision == "待讨论":
            changes = {r["group"]: int(r["correct_pairs"]) - int(ref[r["group"]]["correct_pairs"])
                       for r in rows if r["method"] == winner}
            lines += [
                f"正确对净变化为小簇 {changes['small']:+d}、大簇 {changes['large']:+d}，"
                f"单簇身份 {changes['one_cluster']:+d}、多簇身份 {changes['multiple_clusters']:+d}。"
                "按两个分组分别比较，数值较大的一侧贡献了更多正确对。", "",
            ]
        lines += ["### D. 零样本属性准确率", ""]
        rows = csv_rows(path / "attribute_accuracy.csv")
        lines += table(
            ("特征", "输入", "视角", "属性", "已对齐", "有效标注", "准确率 %", "备注"),
            [("F0", "baseline", "空中/地面", "—", "—", "—", "—", "F0 无属性预测")] + [
                (r["feature"], r["input"], r["view"], r["attribute"], r["joined"], r["eligible"],
                 metric(r, {}, "accuracy"), r["note"]) for r in rows
            ],
        )
        lines += ["### D. 空地同 ID 属性 AUC", ""]
        rows = csv_rows(path / "attribute_auc.csv")
        lines += table(
            ("特征", "输入", "正对", "负对", "AUC"),
            [("F0", "baseline", "—", "—", "—")] + [
                (r["feature"], r["input"], r["positive_pairs"], r["negative_pairs"], metric(r, {}, "auc", 1, 4))
                for r in rows
            ],
        )

    curve(output / "c1_precision.png", c1, baselines, choices)
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary)
