# 冻结基础模型的空地簇关联验证

## 结论

**不建议继续。** 同一配置 CLIP 零样本属性、保比例补边、α=0.25 的 C1 precision 在 v1 从 27.48% 到 27.86%（+0.38 个百分点），在 v2 从 36.75% 到 37.44%（+0.69 个百分点）。

α / β 和输入方式由 train 集 GT 评估结果选出。两个数据集共享同一套参数。这些数字是上限参考，做成模块时需固定常数或用无监督方法确定。

## C1 precision 曲线

较深曲线表示由两数据集共同选定的输入。α=0 与 β=0 都表示 F0。

![两套数据集的 C1 precision](c1_precision.png)

## 协议

- 只提取方案 A train 集的冻结特征。F0 使用原 Stage‑2 的 288×144、AGW+GeM、Stage‑1 checkpoint 的 BN 状态和原图/水平翻转平均。F1/F2/F3 先统一到 256×128，再拉伸到 224×224 或按比例以模型均值补边到 224×224。
- F1 为投影后 L2 归一化的 CLIP embedding。F2 为 L2 归一化的 DINOv2 CLS。F3 拼接六组固定英文 prompt 的组内 softmax 概率，计算余弦时做 L2 归一化。F1/F2 图像前向使用 BF16 autocast，嵌入归一化和属性 softmax 使用 FP32。
- A 对有跨视角同 ID 样本的查询计算余弦 Rank‑1 / mAP。空地 GT 取方案 A loader relabel 前的原身份字段。训练用的独立重编号、原始数据的日期和高度均不参与关联。
- B 调用方案 A 的 k-reciprocal Jaccard 与 DBSCAN，eps=0.6、min_samples=4、k1/k2=30/6。v1 使用方案 A 的稠密实现，v2 使用其稀疏重排序。NMI、ARI 和样本加权纯度按非离群点计算。碎片化以每个 GT ID 在非离群点中出现的不同簇数取平均，全离群身份计 0。
- C1 固定 F0 簇，仅替换原版 PGM 的原型相似度矩阵。C2 用同一特征做聚类与匹配。融合特征拼接分别归一化的两个分块，以 √(1−α) 和 √α 加权。β 组取 α=β/(1+β) 建立融合特征。
- 关联调用青峥版重复匈牙利 PGM。双向映射合并成互异的空地簇对。两个簇的唯一最高频 GT 一致即正确，最高频并列计错。覆盖率分子是正确匹配对数，可由多对匹配覆盖同一 ID，因此同时报告去重 ID 覆盖率。
- D 的 AUC 使用全部跨视角同 ID 图像对，另从异 ID 空地对均匀有放回抽取 10 倍数量，seed=0。属性 GT 只用 MAT 文件 train 表计算分类准确率。上下装颜色和袖长无对应标注字段。属性 AUC 和属性准确率没有对应的 F0 数值。
- 每个特征的输入方式先按相同输入下 α=1 的两数据集 C1 precision 均值选择。再从已选输入的 α / β 配置中最大化两个数据集较小的提升，并用平均提升打破平局。结果表包含两种输入的全部 C1，比对所用的 F0 行同时代表 α=0。

## 运行记录

| 特征 | 模型 / 特征来源 | 锁定版本 | C2 输入 |
| --- | --- | --- | --- |
| F0 | PCLHD AGW+GeM | 见下方 checkpoint SHA-256 | 方案 A 288×144 |
| F1 | [OpenAI CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16) | 57c216476eefef5ab752ec549e440a49ae4ae5f3 | pad |
| F2 | [Meta DINOv2 ViT-B/14](https://huggingface.co/facebook/dinov2-base) | f9e44c814b77203eaa57a6bdbbd535f21ede1415 | pad |
| F3 | F1 + 固定 prompt | 与 F1 同权重，prompt 见 screen.json | pad |

- v1 在昊哥 4090 AutoDL 上使用 `/root/autodl-tmp/wjj/envs/pclhd/bin/python` 和 PyTorch 2.7.1+cu118，CUDA 可见设备 0。空中 8,154 张，地面 3,400 张。A/B/C1/D 用时 2.16 分钟，C2 用时 2.21 分钟。
  - 基线 `/root/autodl-tmp/wjj/replays/qzA_20261204-2149/baseline_v1`，commit `0bb227ad9bb5ec911f6a6449f48d5c07fe821b81`。
  - train 视图 `/root/autodl-tmp/wjj/replays/qzA_20261204-2149/views/v1`。
  - F0 权重 `/root/autodl-tmp/wjj/replays/lab338_v1_seed1_20261204_qFp4FJ/replay_logs/agreid_s1/1/model_best.pth.tar`，SHA-256 `acf7d03153756074cd14b5603bad4002d7c27866e6b3fd1353b192cdbd965a3a`。
- v2 在昊哥 4090 AutoDL 上使用 `/root/autodl-tmp/wjj/envs/pclhd/bin/python` 和 PyTorch 2.7.1+cu118，CUDA 可见设备 0。空中 21,217 张，地面 30,313 张。A/B/C1/D 用时 10.80 分钟，C2 用时 15.73 分钟。
  - 基线 `/root/autodl-tmp/wjj/replays/qzA_20261204-2149/baseline_v2`，commit `24cb5796cdf46032674ccae69a964f1bdfd26530`。
  - train 视图 `/root/autodl-tmp/wjj/replays/qzA_20261204-2149/views/v2`。
  - F0 权重 `/root/autodl-tmp/wjj/replays/qzA_20261204-2149/stage1/v2/model_best.pth.tar`，SHA-256 `375bc03e747165dca00a0e559673a87ec705898c94e4a7b7791526fdcdaa165a`。
- F0 复核。v1 得到空中 262 簇、地面 114 簇，v2 得到空中 732 簇、地面 1,015 簇，均与对应的方案 A seed 1 基线日志第 0 轮一致。
- 实际计算窗口（含 F0 预缓存）为 2026-12-07 14:51:26 CST 至 2026-12-07 15:28:14 CST，总墙钟时间 36.81 分钟。上面的 A/B/C1/D 分段时间从读取已缓存的 F0 开始计算。

默认服务器路径下使用以下命令顺序运行 v1/v2，并重建本报告。可通过 `--dataset v1` 或 `--dataset v2` 单独执行。

```bash
cd /root/autodl-tmp/wjj/fm-probe-runtime/fm_probe
w=/root/autodl-tmp/wjj
PYTHONPATH=$w/fm-probe-runtime/mirror-deps CUDA_VISIBLE_DEVICES=0 \
  $w/envs/pclhd/bin/python -B run_probe.py --dataset both
```

下表的括号是相对同一数据集、同一方向或视角 F0 的差值。百分数差值用百分点，ARI、NMI、AUC 和簇数相关指标使用原单位。

## AG‑ReID.v1

### A. 零样本跨视角检索

| 特征 | 输入 | 方向 | 有效查询数 | Rank-1 % | mAP % |
| --- | --- | --- | --- | --- | --- |
| F0 | baseline | A2G | 8154 | 46.95 | 27.64 |
| F0 | baseline | G2A | 3400 | 49.44 | 32.76 |
| F1 | resize | A2G | 8154 | 13.06 (-33.89) | 4.14 (-23.50) |
| F1 | resize | G2A | 3400 | 10.74 (-38.71) | 4.46 (-28.30) |
| F1 | pad | A2G | 8154 | 14.29 (-32.66) | 4.85 (-22.79) |
| F1 | pad | G2A | 3400 | 12.71 (-36.74) | 5.90 (-26.86) |
| F2 | resize | A2G | 8154 | 5.20 (-41.75) | 3.34 (-24.29) |
| F2 | resize | G2A | 3400 | 3.59 (-45.85) | 3.28 (-29.48) |
| F2 | pad | A2G | 8154 | 9.30 (-37.65) | 4.72 (-22.91) |
| F2 | pad | G2A | 3400 | 3.74 (-45.71) | 3.15 (-29.62) |

### B. 视角内聚类

| 特征 | 输入 | 视角 | 簇数 | 离群点 % | NMI | ARI | 纯度 % | 每 ID 簇数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | baseline | aerial | 262 | 0.66 | 0.8773 | 0.3594 | 92.79 | 2.382 |
| F0 | baseline | ground | 114 | 1.35 | 0.7766 | 0.2999 | 60.58 | 2.777 |
| F1 | resize | aerial | 270 (+8) | 17.92 (+17.26) | 0.8835 (+0.0062) | 0.7477 (+0.3883) | 87.33 (-5.46) | 3.178 (+0.796) |
| F1 | resize | ground | 141 (+27) | 29.21 (+27.85) | 0.6493 (-0.1274) | 0.1850 (-0.1149) | 45.82 (-14.76) | 3.987 (+1.210) |
| F1 | pad | aerial | 245 (-17) | 14.67 (+14.01) | 0.8881 (+0.0107) | 0.7369 (+0.3775) | 86.55 (-6.24) | 2.605 (+0.223) |
| F1 | pad | ground | 121 (+7) | 23.62 (+22.26) | 0.6395 (-0.1371) | 0.1182 (-0.1817) | 42.24 (-18.34) | 3.083 (+0.306) |
| F2 | resize | aerial | 263 (+1) | 13.31 (+12.64) | 0.8225 (-0.0549) | 0.5755 (+0.2161) | 76.29 (-16.50) | 3.529 (+1.146) |
| F2 | resize | ground | 84 (-30) | 16.29 (+14.94) | 0.4296 (-0.3471) | 0.0261 (-0.2738) | 24.95 (-35.64) | 3.242 (+0.465) |
| F2 | pad | aerial | 270 (+8) | 13.09 (+12.42) | 0.8314 (-0.0459) | 0.6038 (+0.2444) | 77.89 (-14.90) | 3.433 (+1.051) |
| F2 | pad | ground | 74 (-40) | 14.88 (+13.53) | 0.4640 (-0.3127) | 0.0419 (-0.2580) | 27.51 (-33.08) | 3.166 (+0.389) |
| F3 | resize | aerial | 164 (-98) | 23.39 (+22.73) | 0.3234 (-0.5539) | 0.0217 (-0.3377) | 21.08 (-71.71) | 5.369 (+2.987) |
| F3 | resize | ground | 55 (-59) | 19.56 (+18.21) | 0.1999 (-0.5768) | 0.0011 (-0.2988) | 10.13 (-50.46) | 2.771 (-0.006) |
| F3 | pad | aerial | 117 (-145) | 20.04 (+19.38) | 0.3037 (-0.5737) | 0.0176 (-0.3418) | 19.91 (-72.88) | 4.223 (+1.841) |
| F3 | pad | ground | 56 (-58) | 17.18 (+15.82) | 0.2124 (-0.5643) | 0.0025 (-0.2974) | 11.54 (-49.04) | 2.662 (-0.115) |

### C1. 固定 F0 簇

| 配置 | 匹配对 | 正确对 | Precision % | 覆盖率 % | 去重覆盖率 % |
| --- | --- | --- | --- | --- | --- |
| F0 | 262 | 72 | 27.48 | 45.86 | 36.94 |
| F1/resize/alpha=0.25 | 262 (+0) | 69 (-3) | 26.34 (-1.15) | 43.95 (-1.91) | 35.67 (-1.27) |
| F1/resize/alpha=0.5 | 262 (+0) | 69 (-3) | 26.34 (-1.15) | 43.95 (-1.91) | 35.03 (-1.91) |
| F1/resize/alpha=0.75 | 262 (+0) | 71 (-1) | 27.10 (-0.38) | 45.22 (-0.64) | 35.67 (-1.27) |
| F1/resize/alpha=1 | 262 (+0) | 44 (-28) | 16.79 (-10.69) | 28.03 (-17.83) | 22.93 (-14.01) |
| F1/pad/alpha=0.25 | 262 (+0) | 71 (-1) | 27.10 (-0.38) | 45.22 (-0.64) | 36.94 (+0.00) |
| F1/pad/alpha=0.5 | 262 (+0) | 71 (-1) | 27.10 (-0.38) | 45.22 (-0.64) | 36.31 (-0.64) |
| F1/pad/alpha=0.75 | 262 (+0) | 72 (+0) | 27.48 (+0.00) | 45.86 (+0.00) | 36.31 (-0.64) |
| F1/pad/alpha=1 | 262 (+0) | 44 (-28) | 16.79 (-10.69) | 28.03 (-17.83) | 24.20 (-12.74) |
| F2/resize/alpha=0.25 | 262 (+0) | 73 (+1) | 27.86 (+0.38) | 46.50 (+0.64) | 37.58 (+0.64) |
| F2/resize/alpha=0.5 | 262 (+0) | 75 (+3) | 28.63 (+1.15) | 47.77 (+1.91) | 37.58 (+0.64) |
| F2/resize/alpha=0.75 | 262 (+0) | 67 (-5) | 25.57 (-1.91) | 42.68 (-3.18) | 34.39 (-2.55) |
| F2/resize/alpha=1 | 262 (+0) | 42 (-30) | 16.03 (-11.45) | 26.75 (-19.11) | 22.29 (-14.65) |
| F2/pad/alpha=0.25 | 262 (+0) | 74 (+2) | 28.24 (+0.76) | 47.13 (+1.27) | 37.58 (+0.64) |
| F2/pad/alpha=0.5 | 262 (+0) | 74 (+2) | 28.24 (+0.76) | 47.13 (+1.27) | 37.58 (+0.64) |
| F2/pad/alpha=0.75 | 262 (+0) | 66 (-6) | 25.19 (-2.29) | 42.04 (-3.82) | 34.39 (-2.55) |
| F2/pad/alpha=1 | 262 (+0) | 43 (-29) | 16.41 (-11.07) | 27.39 (-18.47) | 21.66 (-15.29) |
| F3/resize/alpha=0.25 | 262 (+0) | 72 (+0) | 27.48 (+0.00) | 45.86 (+0.00) | 36.94 (+0.00) |
| F3/resize/alpha=0.5 | 262 (+0) | 71 (-1) | 27.10 (-0.38) | 45.22 (-0.64) | 36.31 (-0.64) |
| F3/resize/alpha=0.75 | 262 (+0) | 74 (+2) | 28.24 (+0.76) | 47.13 (+1.27) | 36.94 (+0.00) |
| F3/resize/alpha=1 | 262 (+0) | 24 (-48) | 9.16 (-18.32) | 15.29 (-30.57) | 13.38 (-23.57) |
| F3/resize/beta=0.25 | 262 (+0) | 71 (-1) | 27.10 (-0.38) | 45.22 (-0.64) | 36.31 (-0.64) |
| F3/resize/beta=0.5 | 262 (+0) | 72 (+0) | 27.48 (+0.00) | 45.86 (+0.00) | 36.94 (+0.00) |
| F3/pad/alpha=0.25 | 262 (+0) | 73 (+1) | 27.86 (+0.38) | 46.50 (+0.64) | 36.94 (+0.00) |
| F3/pad/alpha=0.5 | 262 (+0) | 72 (+0) | 27.48 (+0.00) | 45.86 (+0.00) | 35.03 (-1.91) |
| F3/pad/alpha=0.75 | 262 (+0) | 73 (+1) | 27.86 (+0.38) | 46.50 (+0.64) | 36.31 (-0.64) |
| F3/pad/alpha=1 | 262 (+0) | 33 (-39) | 12.60 (-14.89) | 21.02 (-24.84) | 17.83 (-19.11) |
| F3/pad/beta=0.25 | 262 (+0) | 72 (+0) | 27.48 (+0.00) | 45.86 (+0.00) | 36.94 (+0.00) |
| F3/pad/beta=0.5 | 262 (+0) | 72 (+0) | 27.48 (+0.00) | 45.86 (+0.00) | 36.94 (+0.00) |

### C2. 聚类和匹配均替换

| 配置 | 匹配对 | 正确对 | Precision % | 覆盖率 % | 去重覆盖率 % |
| --- | --- | --- | --- | --- | --- |
| F0 | 262 | 72 | 27.48 | 45.86 | 36.94 |
| F1/pad/alpha=0.25 | 256 (-6) | 71 (-1) | 27.73 (+0.25) | 45.22 (-0.64) | 36.94 (+0.00) |
| F1/pad/alpha=0.5 | 246 (-16) | 66 (-6) | 26.83 (-0.65) | 42.04 (-3.82) | 33.12 (-3.82) |
| F1/pad/alpha=0.75 | 245 (-17) | 60 (-12) | 24.49 (-2.99) | 38.22 (-7.64) | 31.21 (-5.73) |
| F1/pad/alpha=1 | 245 (-17) | 43 (-29) | 17.55 (-9.93) | 27.39 (-18.47) | 23.57 (-13.38) |
| F2/pad/alpha=0.25 | 256 (-6) | 69 (-3) | 26.95 (-0.53) | 43.95 (-1.91) | 34.39 (-2.55) |
| F2/pad/alpha=0.5 | 255 (-7) | 60 (-12) | 23.53 (-3.95) | 38.22 (-7.64) | 30.57 (-6.37) |
| F2/pad/alpha=0.75 | 257 (-5) | 52 (-20) | 20.23 (-7.25) | 33.12 (-12.74) | 26.11 (-10.83) |
| F2/pad/alpha=1 | 270 (+8) | 24 (-48) | 8.89 (-18.59) | 15.29 (-30.57) | 9.55 (-27.39) |
| F3/pad/alpha=0.25 | 260 (-2) | 77 (+5) | 29.62 (+2.13) | 49.04 (+3.18) | 37.58 (+0.64) |
| F3/pad/alpha=0.5 | 252 (-10) | 75 (+3) | 29.76 (+2.28) | 47.77 (+1.91) | 38.22 (+1.27) |
| F3/pad/alpha=0.75 | 231 (-31) | 66 (-6) | 28.57 (+1.09) | 42.04 (-3.82) | 36.94 (+0.00) |
| F3/pad/alpha=1 | 117 (-145) | 2 (-70) | 1.71 (-25.77) | 1.27 (-44.59) | 1.27 (-35.67) |
| F3/pad/beta=0.25 | 260 (-2) | 79 (+7) | 30.38 (+2.90) | 50.32 (+4.46) | 38.85 (+1.91) |
| F3/pad/beta=0.5 | 264 (+2) | 78 (+6) | 29.55 (+2.06) | 49.68 (+3.82) | 38.85 (+1.91) |

### C1. 最佳共享配置的簇分组

按 F0 空中簇中位数 28.0 张分大小簇。小簇不超过中位数，碎片多指簇主导身份出现在多个 F0 空中簇中。

| 配置 | 组 | 匹配对 | 正确对 | Precision % |
| --- | --- | --- | --- | --- |
| F0 | small | 134 | 37 | 27.61 |
| F0 | large | 128 | 35 | 27.34 |
| F0 | one_cluster | 56 | 27 | 48.21 |
| F0 | multiple_clusters | 203 | 45 | 22.17 |
| F0 | tied_dominant | 3 | 0 | 0.00 |
| F3/pad/alpha=0.25 | small | 134 (+0) | 38 (+1) | 28.36 (+0.75) |
| F3/pad/alpha=0.25 | large | 128 (+0) | 35 (+0) | 27.34 (+0.00) |
| F3/pad/alpha=0.25 | one_cluster | 56 (+0) | 27 (+0) | 48.21 (+0.00) |
| F3/pad/alpha=0.25 | multiple_clusters | 203 (+0) | 46 (+1) | 22.66 (+0.49) |
| F3/pad/alpha=0.25 | tied_dominant | 3 (+0) | 0 (+0) | 0.00 (+0.00) |

### D. 零样本属性准确率

| 特征 | 输入 | 视角 | 属性 | 已对齐 | 有效标注 | 准确率 % | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | baseline | 空中/地面 | — | — | — | — | F0 无属性预测 |
| F3 | resize | aerial | upper_color | 7727 | 0 | — | no corresponding annotation field |
| F3 | resize | aerial | lower_color | 7727 | 0 | — | no corresponding annotation field |
| F3 | resize | aerial | lower_type | 7727 | 5990 | 46.51 | jeans/leggings/pants mapped to long pants; other types outside prompt taxonomy |
| F3 | resize | aerial | sleeve_length | 7727 | 0 | — | no corresponding annotation field |
| F3 | resize | aerial | backpack | 7727 | 7361 | 50.44 | unknown or occluded labels omitted |
| F3 | resize | aerial | hat | 7727 | 1182 | 63.45 | unknown or occluded labels omitted |
| F3 | resize | ground | upper_color | 3332 | 0 | — | no corresponding annotation field |
| F3 | resize | ground | lower_color | 3332 | 0 | — | no corresponding annotation field |
| F3 | resize | ground | lower_type | 3332 | 2703 | 58.49 | jeans/leggings/pants mapped to long pants; other types outside prompt taxonomy |
| F3 | resize | ground | sleeve_length | 3332 | 0 | — | no corresponding annotation field |
| F3 | resize | ground | backpack | 3332 | 3140 | 52.61 | unknown or occluded labels omitted |
| F3 | resize | ground | hat | 3332 | 407 | 46.93 | unknown or occluded labels omitted |
| F3 | pad | aerial | upper_color | 7727 | 0 | — | no corresponding annotation field |
| F3 | pad | aerial | lower_color | 7727 | 0 | — | no corresponding annotation field |
| F3 | pad | aerial | lower_type | 7727 | 5990 | 37.33 | jeans/leggings/pants mapped to long pants; other types outside prompt taxonomy |
| F3 | pad | aerial | sleeve_length | 7727 | 0 | — | no corresponding annotation field |
| F3 | pad | aerial | backpack | 7727 | 7361 | 45.13 | unknown or occluded labels omitted |
| F3 | pad | aerial | hat | 7727 | 1182 | 59.90 | unknown or occluded labels omitted |
| F3 | pad | ground | upper_color | 3332 | 0 | — | no corresponding annotation field |
| F3 | pad | ground | lower_color | 3332 | 0 | — | no corresponding annotation field |
| F3 | pad | ground | lower_type | 3332 | 2703 | 47.32 | jeans/leggings/pants mapped to long pants; other types outside prompt taxonomy |
| F3 | pad | ground | sleeve_length | 3332 | 0 | — | no corresponding annotation field |
| F3 | pad | ground | backpack | 3332 | 3140 | 48.18 | unknown or occluded labels omitted |
| F3 | pad | ground | hat | 3332 | 407 | 53.07 | unknown or occluded labels omitted |

### D. 空地同 ID 属性 AUC

| 特征 | 输入 | 正对 | 负对 | AUC |
| --- | --- | --- | --- | --- |
| F0 | baseline | — | — | — |
| F3 | resize | 319753 | 3197530 | 0.5718 |
| F3 | pad | 319753 | 3197530 | 0.6350 |

## AG‑ReID.v2

### A. 零样本跨视角检索

| 特征 | 输入 | 方向 | 有效查询数 | Rank-1 % | mAP % |
| --- | --- | --- | --- | --- | --- |
| F0 | baseline | A2G | 21217 | 48.32 | 23.61 |
| F0 | baseline | G2A | 30313 | 41.76 | 24.63 |
| F1 | resize | A2G | 21217 | 8.59 (-39.73) | 1.26 (-22.35) |
| F1 | resize | G2A | 30313 | 4.92 (-36.85) | 1.74 (-22.88) |
| F1 | pad | A2G | 21217 | 9.89 (-38.43) | 1.66 (-21.95) |
| F1 | pad | G2A | 30313 | 6.03 (-35.73) | 2.33 (-22.30) |
| F2 | resize | A2G | 21217 | 3.44 (-44.88) | 1.06 (-22.55) |
| F2 | resize | G2A | 30313 | 2.10 (-39.67) | 1.27 (-23.36) |
| F2 | pad | A2G | 21217 | 3.42 (-44.91) | 1.19 (-22.42) |
| F2 | pad | G2A | 30313 | 2.23 (-39.53) | 1.28 (-23.35) |

### B. 视角内聚类

| 特征 | 输入 | 视角 | 簇数 | 离群点 % | NMI | ARI | 纯度 % | 每 ID 簇数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | baseline | aerial | 732 | 1.23 | 0.9217 | 0.4575 | 92.09 | 2.061 |
| F0 | baseline | ground | 1015 | 1.82 | 0.8960 | 0.4656 | 87.31 | 3.217 |
| F1 | resize | aerial | 786 (+54) | 32.25 (+31.02) | 0.9062 (-0.0155) | 0.7012 (+0.2437) | 87.03 (-5.06) | 2.398 (+0.337) |
| F1 | resize | ground | 1435 (+420) | 40.27 (+38.46) | 0.7940 (-0.1020) | 0.2228 (-0.2428) | 69.49 (-17.81) | 6.120 (+2.903) |
| F1 | pad | aerial | 755 (+23) | 26.11 (+24.88) | 0.9122 (-0.0095) | 0.6271 (+0.1696) | 87.71 (-4.37) | 2.163 (+0.102) |
| F1 | pad | ground | 1428 (+413) | 30.66 (+28.84) | 0.8234 (-0.0727) | 0.2558 (-0.2097) | 75.07 (-12.23) | 5.353 (+2.136) |
| F2 | resize | aerial | 798 (+66) | 21.67 (+20.44) | 0.8264 (-0.0953) | 0.3893 (-0.0683) | 69.63 (-22.46) | 3.785 (+1.724) |
| F2 | resize | ground | 1157 (+142) | 29.68 (+27.86) | 0.6953 (-0.2008) | 0.0966 (-0.3690) | 49.14 (-38.16) | 7.678 (+4.461) |
| F2 | pad | aerial | 755 (+23) | 21.37 (+20.14) | 0.8269 (-0.0948) | 0.4433 (-0.0142) | 69.30 (-22.79) | 3.707 (+1.646) |
| F2 | pad | ground | 1134 (+119) | 26.68 (+24.87) | 0.6850 (-0.2111) | 0.0434 (-0.4222) | 48.90 (-38.41) | 6.583 (+3.366) |
| F3 | resize | aerial | 605 (-127) | 34.22 (+32.99) | 0.4549 (-0.4668) | 0.0164 (-0.4411) | 23.34 (-68.75) | 7.061 (+5.000) |
| F3 | resize | ground | 951 (-64) | 37.90 (+36.09) | 0.4264 (-0.4696) | 0.0028 (-0.4628) | 15.68 (-71.63) | 12.732 (+9.515) |
| F3 | pad | aerial | 515 (-217) | 30.67 (+29.44) | 0.4210 (-0.5007) | 0.0176 (-0.4399) | 19.19 (-72.90) | 6.980 (+4.919) |
| F3 | pad | ground | 904 (-111) | 34.26 (+32.44) | 0.4300 (-0.4661) | 0.0030 (-0.4625) | 16.45 (-70.86) | 11.505 (+8.288) |

### C1. 固定 F0 簇

| 配置 | 匹配对 | 正确对 | Precision % | 覆盖率 % | 去重覆盖率 % |
| --- | --- | --- | --- | --- | --- |
| F0 | 1015 | 373 | 36.75 | 63.22 | 47.63 |
| F1/resize/alpha=0.25 | 1015 (+0) | 377 (+4) | 37.14 (+0.39) | 63.90 (+0.68) | 48.31 (+0.68) |
| F1/resize/alpha=0.5 | 1015 (+0) | 371 (-2) | 36.55 (-0.20) | 62.88 (-0.34) | 48.14 (+0.51) |
| F1/resize/alpha=0.75 | 1015 (+0) | 371 (-2) | 36.55 (-0.20) | 62.88 (-0.34) | 47.63 (+0.00) |
| F1/resize/alpha=1 | 1015 (+0) | 153 (-220) | 15.07 (-21.67) | 25.93 (-37.29) | 22.71 (-24.92) |
| F1/pad/alpha=0.25 | 1015 (+0) | 373 (+0) | 36.75 (+0.00) | 63.22 (+0.00) | 48.14 (+0.51) |
| F1/pad/alpha=0.5 | 1015 (+0) | 382 (+9) | 37.64 (+0.89) | 64.75 (+1.53) | 48.47 (+0.85) |
| F1/pad/alpha=0.75 | 1015 (+0) | 378 (+5) | 37.24 (+0.49) | 64.07 (+0.85) | 47.63 (+0.00) |
| F1/pad/alpha=1 | 1015 (+0) | 188 (-185) | 18.52 (-18.23) | 31.86 (-31.36) | 26.95 (-20.68) |
| F2/resize/alpha=0.25 | 1015 (+0) | 361 (-12) | 35.57 (-1.18) | 61.19 (-2.03) | 46.44 (-1.19) |
| F2/resize/alpha=0.5 | 1015 (+0) | 360 (-13) | 35.47 (-1.28) | 61.02 (-2.20) | 46.95 (-0.68) |
| F2/resize/alpha=0.75 | 1015 (+0) | 339 (-34) | 33.40 (-3.35) | 57.46 (-5.76) | 45.59 (-2.03) |
| F2/resize/alpha=1 | 1015 (+0) | 127 (-246) | 12.51 (-24.24) | 21.53 (-41.69) | 19.83 (-27.80) |
| F2/pad/alpha=0.25 | 1015 (+0) | 367 (-6) | 36.16 (-0.59) | 62.20 (-1.02) | 46.44 (-1.19) |
| F2/pad/alpha=0.5 | 1015 (+0) | 356 (-17) | 35.07 (-1.67) | 60.34 (-2.88) | 46.78 (-0.85) |
| F2/pad/alpha=0.75 | 1015 (+0) | 317 (-56) | 31.23 (-5.52) | 53.73 (-9.49) | 43.73 (-3.90) |
| F2/pad/alpha=1 | 1015 (+0) | 129 (-244) | 12.71 (-24.04) | 21.86 (-41.36) | 18.81 (-28.81) |
| F3/resize/alpha=0.25 | 1015 (+0) | 381 (+8) | 37.54 (+0.79) | 64.58 (+1.36) | 48.31 (+0.68) |
| F3/resize/alpha=0.5 | 1015 (+0) | 379 (+6) | 37.34 (+0.59) | 64.24 (+1.02) | 47.46 (-0.17) |
| F3/resize/alpha=0.75 | 1015 (+0) | 369 (-4) | 36.35 (-0.39) | 62.54 (-0.68) | 47.29 (-0.34) |
| F3/resize/alpha=1 | 1015 (+0) | 78 (-295) | 7.68 (-29.06) | 13.22 (-50.00) | 11.36 (-36.27) |
| F3/resize/beta=0.25 | 1015 (+0) | 376 (+3) | 37.04 (+0.30) | 63.73 (+0.51) | 47.97 (+0.34) |
| F3/resize/beta=0.5 | 1015 (+0) | 383 (+10) | 37.73 (+0.99) | 64.92 (+1.69) | 48.31 (+0.68) |
| F3/pad/alpha=0.25 | 1015 (+0) | 380 (+7) | 37.44 (+0.69) | 64.41 (+1.19) | 48.47 (+0.85) |
| F3/pad/alpha=0.5 | 1015 (+0) | 382 (+9) | 37.64 (+0.89) | 64.75 (+1.53) | 47.63 (+0.00) |
| F3/pad/alpha=0.75 | 1015 (+0) | 369 (-4) | 36.35 (-0.39) | 62.54 (-0.68) | 46.61 (-1.02) |
| F3/pad/alpha=1 | 1015 (+0) | 81 (-292) | 7.98 (-28.77) | 13.73 (-49.49) | 11.86 (-35.76) |
| F3/pad/beta=0.25 | 1015 (+0) | 376 (+3) | 37.04 (+0.30) | 63.73 (+0.51) | 48.14 (+0.51) |
| F3/pad/beta=0.5 | 1015 (+0) | 384 (+11) | 37.83 (+1.08) | 65.08 (+1.86) | 48.98 (+1.36) |

### C2. 聚类和匹配均替换

| 配置 | 匹配对 | 正确对 | Precision % | 覆盖率 % | 去重覆盖率 % |
| --- | --- | --- | --- | --- | --- |
| F0 | 1015 | 373 | 36.75 | 63.22 | 47.63 |
| F1/pad/alpha=0.25 | 988 (-27) | 369 (-4) | 37.35 (+0.60) | 62.54 (-0.68) | 48.47 (+0.85) |
| F1/pad/alpha=0.5 | 964 (-51) | 366 (-7) | 37.97 (+1.22) | 62.03 (-1.19) | 46.95 (-0.68) |
| F1/pad/alpha=0.75 | 943 (-72) | 372 (-1) | 39.45 (+2.70) | 63.05 (-0.17) | 47.63 (+0.00) |
| F1/pad/alpha=1 | 1428 (+413) | 206 (-167) | 14.43 (-22.32) | 34.92 (-28.31) | 25.25 (-22.37) |
| F2/pad/alpha=0.25 | 974 (-41) | 350 (-23) | 35.93 (-0.81) | 59.32 (-3.90) | 44.75 (-2.88) |
| F2/pad/alpha=0.5 | 953 (-62) | 323 (-50) | 33.89 (-2.86) | 54.75 (-8.47) | 41.53 (-6.10) |
| F2/pad/alpha=0.75 | 937 (-78) | 245 (-128) | 26.15 (-10.60) | 41.53 (-21.69) | 33.56 (-14.07) |
| F2/pad/alpha=1 | 1134 (+119) | 73 (-300) | 6.44 (-30.31) | 12.37 (-50.85) | 8.47 (-39.15) |
| F3/pad/alpha=0.25 | 1003 (-12) | 385 (+12) | 38.38 (+1.64) | 65.25 (+2.03) | 48.14 (+0.51) |
| F3/pad/alpha=0.5 | 970 (-45) | 373 (+0) | 38.45 (+1.70) | 63.22 (+0.00) | 48.64 (+1.02) |
| F3/pad/alpha=0.75 | 944 (-71) | 328 (-45) | 34.75 (-2.00) | 55.59 (-7.63) | 45.59 (-2.03) |
| F3/pad/alpha=1 | 904 (-111) | 18 (-355) | 1.99 (-34.76) | 3.05 (-60.17) | 2.54 (-45.08) |
| F3/pad/beta=0.25 | 1008 (-7) | 381 (+8) | 37.80 (+1.05) | 64.58 (+1.36) | 47.97 (+0.34) |
| F3/pad/beta=0.5 | 1003 (-12) | 396 (+23) | 39.48 (+2.73) | 67.12 (+3.90) | 49.32 (+1.69) |

### C1. 最佳共享配置的簇分组

按 F0 空中簇中位数 26.0 张分大小簇。小簇不超过中位数，碎片多指簇主导身份出现在多个 F0 空中簇中。

| 配置 | 组 | 匹配对 | 正确对 | Precision % |
| --- | --- | --- | --- | --- |
| F0 | small | 517 | 187 | 36.17 |
| F0 | large | 498 | 186 | 37.35 |
| F0 | one_cluster | 294 | 117 | 39.80 |
| F0 | multiple_clusters | 716 | 256 | 35.75 |
| F0 | tied_dominant | 5 | 0 | 0.00 |
| F3/pad/alpha=0.25 | small | 509 (-8) | 188 (+1) | 36.94 (+0.76) |
| F3/pad/alpha=0.25 | large | 506 (+8) | 192 (+6) | 37.94 (+0.60) |
| F3/pad/alpha=0.25 | one_cluster | 295 (+1) | 122 (+5) | 41.36 (+1.56) |
| F3/pad/alpha=0.25 | multiple_clusters | 715 (-1) | 258 (+2) | 36.08 (+0.33) |
| F3/pad/alpha=0.25 | tied_dominant | 5 (+0) | 0 (+0) | 0.00 (+0.00) |

### D. 零样本属性准确率

| 特征 | 输入 | 视角 | 属性 | 已对齐 | 有效标注 | 准确率 % | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | baseline | 空中/地面 | — | — | — | — | F0 无属性预测 |
| F3 | resize | aerial | upper_color | 21217 | 0 | — | no corresponding annotation field |
| F3 | resize | aerial | lower_color | 21217 | 0 | — | no corresponding annotation field |
| F3 | resize | aerial | lower_type | 21217 | 18926 | 44.33 | jeans/leggings/pants mapped to long pants; other types outside prompt taxonomy |
| F3 | resize | aerial | sleeve_length | 21217 | 0 | — | no corresponding annotation field |
| F3 | resize | aerial | backpack | 21217 | 20592 | 51.74 | unknown or occluded labels omitted |
| F3 | resize | aerial | hat | 21217 | 3286 | 43.34 | unknown or occluded labels omitted |
| F3 | resize | ground | upper_color | 30313 | 0 | — | no corresponding annotation field |
| F3 | resize | ground | lower_color | 30313 | 0 | — | no corresponding annotation field |
| F3 | resize | ground | lower_type | 30313 | 26750 | 58.92 | jeans/leggings/pants mapped to long pants; other types outside prompt taxonomy |
| F3 | resize | ground | sleeve_length | 30313 | 0 | — | no corresponding annotation field |
| F3 | resize | ground | backpack | 30313 | 28802 | 48.10 | unknown or occluded labels omitted |
| F3 | resize | ground | hat | 30313 | 3600 | 45.58 | unknown or occluded labels omitted |
| F3 | pad | aerial | upper_color | 21217 | 0 | — | no corresponding annotation field |
| F3 | pad | aerial | lower_color | 21217 | 0 | — | no corresponding annotation field |
| F3 | pad | aerial | lower_type | 21217 | 18926 | 32.76 | jeans/leggings/pants mapped to long pants; other types outside prompt taxonomy |
| F3 | pad | aerial | sleeve_length | 21217 | 0 | — | no corresponding annotation field |
| F3 | pad | aerial | backpack | 21217 | 20592 | 50.71 | unknown or occluded labels omitted |
| F3 | pad | aerial | hat | 21217 | 3286 | 39.59 | unknown or occluded labels omitted |
| F3 | pad | ground | upper_color | 30313 | 0 | — | no corresponding annotation field |
| F3 | pad | ground | lower_color | 30313 | 0 | — | no corresponding annotation field |
| F3 | pad | ground | lower_type | 30313 | 26750 | 51.74 | jeans/leggings/pants mapped to long pants; other types outside prompt taxonomy |
| F3 | pad | ground | sleeve_length | 30313 | 0 | — | no corresponding annotation field |
| F3 | pad | ground | backpack | 30313 | 28802 | 47.03 | unknown or occluded labels omitted |
| F3 | pad | ground | hat | 30313 | 3600 | 47.22 | unknown or occluded labels omitted |

### D. 空地同 ID 属性 AUC

| 特征 | 输入 | 正对 | 负对 | AUC |
| --- | --- | --- | --- | --- |
| F0 | baseline | — | — | — |
| F3 | resize | 2002436 | 20024360 | 0.5913 |
| F3 | pad | 2002436 | 20024360 | 0.6084 |
