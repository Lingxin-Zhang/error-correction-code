# OFEC 研究项目（中文说明）

> 英文主文档保留在 `README.md`。本文件是中文使用说明和架构导读。

## 1. 项目在做什么
本项目实现一条可复现实验链路（研究版）：

`比特流 -> OFEC编码 -> 16QAM调制 -> AWGN信道 -> 硬判决解调 -> iBDD解码 -> CNN后处理(可选)`

当前重点是：
1. eBCH(256,239) 组件码可运行。
2. OFEC 映射与双重保护约束可检查。
3. iBDD 主循环可运行并输出统计。
4. CNN 后处理可开关控制（`enable_cnn_postprocess`）。
5. 可以跑 SNR/EsN0 曲线并导出图表。

## 2. 项目架构（按模块）
核心代码在 `src/ofec_research/`：

1. `component_code/`
- 组件码接口与后端工厂。
- `real_ebch` 与 `placeholder`。

2. `ofec/`
- OFEC 数据结构、映射、编码、覆盖检查。

3. `ibdd/`
- HD-only iBDD 迭代解码主循环。

4. `eval/`
- `no_spr`：基线评测。
- `compare`：iBDD 与 iBDD+CNN 对比。
- `compare_policy`：后处理策略/阈值扫描。

5. `cnn_data/` + `cnn_v1/`
- 数据集读取、DataLoader、CNN 训练与推理。

6. `report/`
- 聚合 CSV 并生成图表（含 SNR 与 Es/N0 维度）。

7. `manifest/`
- 记录每次运行的输入、输出、配置和元信息，便于复现。

## 3. 目录结构（常用）
1. `configs/`：配置文件（推荐只改配置，不改代码硬编码）。
2. `scripts/`：演示脚本与一键脚本。
3. `tests/`：单元测试与 smoke 测试。
4. `artifacts/`：实验输出结果。

## 4. 快速运行
在项目根目录执行：

```powershell
pip install -e .[dev]
python -m pytest -q
```

常用演示：

```powershell
$env:PYTHONPATH='src'; python scripts/demo_no_spr_eval.py
$env:PYTHONPATH='src'; python scripts/demo_compare_eval.py
$env:PYTHONPATH='src'; python scripts/demo_report.py
```

iBDD 解码成功/失败可视化：

```powershell
$env:PYTHONPATH='src'; python scripts/demo_ibdd_visualize.py --output-dir artifacts/ibdd_visualization --seed 42 --flip-count 8
```

批量挖掘 iBDD 未通过样本（可调 SNR）：

```powershell
$env:PYTHONPATH='src'; python scripts/demo_mining_failed_batch.py --output-dir artifacts/mining_failed_batch --snr-db-list 4.0,6.0 --target-failed-per-snr 10 --max-frames-per-snr 200 --seed 42
```

批量可视化失败样本：

```powershell
$env:PYTHONPATH='src'; python scripts/demo_mining_visualize_batch.py --input-dir artifacts/mining_failed_batch --output-dir artifacts/mining_failed_batch_viz --max-samples 100
```

## 5. 一键封板（推荐）
使用冻结配置一键跑完整评测链路（含 CNN 开/关、报告聚合）：

```powershell
$env:PYTHONPATH='src'; python scripts/demo_freeze_pipeline.py --config configs/freeze_oif_mainline.yaml --quick
```

不加 `--quick` 会按冻结配置全量跑。

关键产物目录：
- `artifacts/freeze_oif_mainline/`

关键文件：
1. `eval_no_spr/curve_points.csv`
2. `eval_compare_off/compare_points.csv`
3. `eval_compare_on/compare_points.csv`
4. `report/ber_vs_snr.png`
5. `report/ber_vs_esn0.png`
6. `pipeline_summary.json`
7. `manifests/manifest_*.json`

## 5.1 iBDD 可视化输出说明
可视化脚本会对比“编码端信息矩阵”和“iBDD前后硬判决矩阵”，并输出：

1. `*_truth.png`：编码端信息（真值）
2. `*_hard_before.png`：iBDD 输入硬判决
3. `*_hard_after.png`：iBDD 输出硬判决
4. `*_before_error.png`：解码前错误位
5. `*_after_error.png`：解码后残余错误位
6. `*_corrected.png`：被成功纠正的位
7. `*_unresolved.png`：未解决位（可作为 stall/residual 训练标签参考）
8. `*_failure_map.png`：iBDD 失败标记图
9. `*_summary.json`：成功/失败统计（含 pre/post error bit 数）

## 5.2 批量失败样本挖掘与可视化
你现在可以先不启用 CNN，只跑 iBDD，然后专门收集“iBDD 后仍有错误”的样本用于训练集构建。

失败样本挖掘会输出：
1. `sample_*.npz`（包含 `truth_bits`, `hard_bits_before`, `hard_bits_after` 等）
2. `failed_samples_index.csv`（样本索引）
3. `failed_samples_summary.json`（汇总）

批量可视化会输出：
1. 每个样本一个子目录（含 `truth.png`, `before_error.png`, `after_error.png`, `unresolved.png` 等）
2. `visualization_index.csv`
3. `visualization_summary.json`

## 6. 关键配置说明
1. `configs/default.yaml`：日常开发配置。
2. `configs/freeze_oif_mainline.yaml`：封板/复现配置。

关键开关：
1. `eval_compare.enable_cnn_postprocess`
- `false`：只看 iBDD 基线（CNN分支镜像基线）。
- `true`：iBDD 后接 CNN 后处理。

2. `component_code.backend`
- `real_ebch` / `placeholder`。

## 7. 已知边界（研究版）
1. 当前是研究版实现，不是完整标准认证实现。
2. eBCH 已有向量回归门，但官方 OIF 规范向量仍可继续补齐。
3. OFEC 与 iBDD 的标准条文细节还有剩余 TODO（见英文 README）。
4. 若本地没有训练好的 CNN checkpoint，一键脚本会为 smoke 流程生成一个随机初始化 checkpoint（用于流程跑通，不代表模型性能）。

## 8. 你最常用的三条命令
```powershell
# 基线链路（无CNN）
$env:PYTHONPATH='src'; python scripts/demo_no_spr_eval.py

# 对比链路（可用配置开关控制CNN）
$env:PYTHONPATH='src'; python scripts/demo_compare_eval.py

# 报告图（含 BER vs SNR / BER vs EsN0）
$env:PYTHONPATH='src'; python scripts/demo_report.py
```
