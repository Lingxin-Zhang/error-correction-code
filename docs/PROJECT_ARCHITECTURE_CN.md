# 项目架构说明（中文）

本文档用于帮助快速理解仓库结构、每个目录下有哪些文件、每个文件负责什么。

## 1. 顶层目录总览

```text
error_correction_cnn/
├── configs/                 # 配置文件
├── docs/                    # 说明文档
├── scripts/                 # 可直接运行的示例/入口脚本
├── src/ofec_research/       # 核心实现代码
├── tests/                   # 测试用例
├── README.md                # 英文主说明
├── README_CN.md             # 中文说明
├── PROJECT_LOG.md           # 项目迭代日志
├── memory.md                # 长期规则记忆
├── pyproject.toml           # Python 项目配置
└── .gitignore               # 忽略生成物（artifacts、缓存等）
```

## 2. 根目录文件说明

- `README.md`：英文主说明，包含目标、当前进度、运行命令、契约说明。
- `README_CN.md`：中文使用说明，覆盖主链路和常用脚本。
- `PROJECT_LOG.md`：按日期记录每轮子任务做了什么、如何验证、结果如何。
- `memory.md`：长期约束记录（通常不频繁修改）。
- `pyproject.toml`：依赖、包信息、开发工具配置。
- `.gitignore`：忽略运行产物与缓存，保证仓库精简。

## 3. `configs/` 配置文件

- `configs/default.yaml`
  - 日常开发和 demo 使用的默认配置。
  - 覆盖 OFEC、iBDD、评测、mining、CNN、report、manifest 等参数。
- `configs/freeze_oif_mainline.yaml`
  - “一键冻结/封板”场景的配置。
  - 用于统一产出固定目录下的评测结果与报告。

## 4. `docs/` 文档目录

- `docs/research_spec.md`
  - 研究版实现边界与术语说明。
- `docs/PROJECT_ARCHITECTURE_CN.md`
  - 当前文件：项目架构与逐文件说明。

## 5. `scripts/` 运行脚本目录

- `scripts/check_env.py`：环境检查脚本（依赖与基础运行条件）。
- `scripts/demo_ofec_encode.py`：OFEC 编码演示。
- `scripts/demo_ibdd.py`：iBDD 迭代解码演示。
- `scripts/demo_no_spr_eval.py`：No-SPR 主链路评测（OFEC->16QAM->AWGN->demod->iBDD）。
- `scripts/demo_compare_eval.py`：iBDD 与 iBDD+CNN 对比评测演示。
- `scripts/demo_compare_policy_eval.py`：不同 CNN 后处理策略/阈值对比评测演示。
- `scripts/demo_mining.py`：mining 基础流程演示。
- `scripts/demo_mining_failed_batch.py`：批量挖掘 iBDD 失败样本。
- `scripts/demo_mining_visualize_batch.py`：对失败样本批量可视化。
- `scripts/demo_ibdd_visualize.py`：单样本 iBDD 前后对比可视化。
- `scripts/demo_dataloader.py`：CNN 数据集与 DataLoader 演示。
- `scripts/train_cnn_v1.py`：CNN v1 训练入口。
- `scripts/infer_cnn_v1.py`：CNN v1 推理入口。
- `scripts/demo_report.py`：评测结果聚合与图表输出演示。
- `scripts/demo_freeze_pipeline.py`：一键跑完整评测+报告+manifest 的封板脚本。

## 6. `src/ofec_research/` 核心代码目录

### 6.1 包级与通用模块

- `src/ofec_research/__init__.py`：包导出入口。
- `src/ofec_research/cli.py`：命令行入口（含 dry-run 等逻辑）。
- `src/ofec_research/config.py`：配置加载、配置对象定义、SNR/EsN0 转换等。
- `src/ofec_research/run_metadata.py`：运行元数据写入工具。

### 6.2 `component_code/`（组件码抽象与后端）

- `component_code/__init__.py`：组件码模块导出。
- `component_code/base.py`：
  - `ComponentCode` 统一接口定义。
  - `BDDStatus` 三状态定义（valid/corrected/failure）。
- `component_code/placeholder_ebch.py`：占位 eBCH 适配器（研究版可运行路径）。
- `component_code/real_ebch.py`：`real_ebch` 实现路径（含可用性与行为约束）。
- `component_code/factory.py`：
  - 后端构建工厂（placeholder / real_ebch）。
  - strict/fallback 策略与 build meta。
- `component_code/vector_suite.py`：组件码向量回归/一致性检查辅助。

### 6.3 `ofec/`（OFEC 拓扑、映射、编码）

- `ofec/__init__.py`：OFEC 模块导出。
- `ofec/encoder.py`：
  - `OFECConfig`、`OFECMapping`、`OFECEncodedBlock` 等数据结构。
  - bit 与 component 的双向映射维护。
  - 双重保护检查、OIF 坐标与输出顺序 gate。
  - `OFECEncoder.encode()` 编码流程实现。

### 6.4 `ibdd/`（HD-only iBDD 解码）

- `ibdd/__init__.py`：iBDD 模块导出。
- `ibdd/runner.py`：
  - `IBDDConfig`、`IBDDResult` 定义。
  - row/col 交替迭代主循环。
  - BDD 三状态按轮/方向统计。
  - 早停逻辑与 failure_map 输出。

### 6.5 `eval/`（评测流程）

- `eval/__init__.py`：评测模块导出。
- `eval/no_spr.py`：
  - No-SPR 基线评测主链路（16QAM/AWGN/hard demod/iBDD）。
  - BER/FER 统计与 CSV/JSON 导出。
- `eval/compare.py`：
  - iBDD 与 iBDD+CNN 双分支同帧对比评测。
- `eval/compare_policy.py`：
  - CNN 后处理策略与阈值扫描评测。
  - 支持低 BER 区间稳定化停止策略。

### 6.6 `mining/`（样本挖掘）

- `mining/__init__.py`：mining 模块导出。
- `mining/pipeline.py`：
  - 单样本挖掘流程。
  - 生成 `truth_bits`、`hard_bits_before/after`、`corrected/unresolved` mask。
- `mining/batch_failed.py`：
  - 批量挖掘 iBDD 未通过样本。
  - 导出 index/summary/npz。

### 6.7 `visualization/`（可视化）

- `visualization/__init__.py`：可视化模块导出。
- `visualization/ibdd_case.py`：单样本 iBDD 前后对比可视化（truth/before/after/error map）。
- `visualization/mining_batch.py`：批量样本可视化输出（按 sample_id 目录保存图）。

### 6.8 `cnn_data/`（CNN 数据输入）

- `cnn_data/__init__.py`：数据集模块导出。
- `cnn_data/dataset.py`：
  - NPZ 样本索引构建。
  - train/val 划分（seed 可复现）。
  - `MiningTorchDataset` 与 DataLoader 构建。

### 6.9 `cnn_v1/`（CNN 训练与推理）

- `cnn_v1/__init__.py`：CNN v1 模块导出。
- `cnn_v1/model.py`：轻量 2D CNN 模型定义。
- `cnn_v1/metrics.py`：precision/recall/f1 等指标函数。
- `cnn_v1/train.py`：训练循环、checkpoint 保存、训练日志。
- `cnn_v1/infer.py`：加载 checkpoint 推理并导出预测结果。

### 6.10 `report/`（聚合与图表）

- `report/__init__.py`：报告模块导出。
- `report/aggregate.py`：
  - 汇总 no_spr / compare / policy 结果。
  - 输出 summary 表和图（BER vs SNR / gain vs threshold）。

### 6.11 `manifest/`（可复现清单）

- `manifest/__init__.py`：manifest 模块导出。
- `manifest/core.py`：
  - run manifest 创建/写入/读取。
  - 上下游产物关联与追溯。

### 6.12 `alignment/`（标准对齐 gate）

- `alignment/__init__.py`：alignment 模块导出。
- `alignment/gates.py`：
  - 组件码参数 gate。
  - OFEC 映射一致性 gate。
  - iBDD 统计守恒 gate。
  - 报告写出工具。

## 7. `tests/` 测试目录（逐文件）

- `tests/test_component_code.py`：组件码接口与 BDD 三状态基础行为测试。
- `tests/test_component_code_factory.py`：后端工厂、strict/fallback 行为测试。
- `tests/test_real_ebch.py`：real_ebch 基本行为与可纠/不可纠案例测试。
- `tests/test_ofec_encode.py`：OFEC 编码输出、映射一致性、双重覆盖测试。
- `tests/test_ibdd_runner.py`：iBDD 迭代、状态统计、早停逻辑测试。
- `tests/test_eval_no_spr.py`：No-SPR 评测流程与指标/导出字段测试。
- `tests/test_eval_compare.py`：compare 双分支输出与字段一致性测试。
- `tests/test_eval_compare_policy.py`：policy/threshold/停止策略测试。
- `tests/test_mining_pipeline.py`：mining 样本字段、mask 合法性测试。
- `tests/test_failed_mining_batch.py`：批量失败样本挖掘导出测试。
- `tests/test_ibdd_visualization.py`：单样本可视化文件输出测试。
- `tests/test_mining_batch_visualize.py`：批量可视化输出测试。
- `tests/test_cnn_data.py`：Dataset/DataLoader 输入输出契约测试。
- `tests/test_cnn_v1.py`：CNN 前向、训练一步、checkpoint、推理字段测试。
- `tests/test_report_aggregation.py`：报告聚合与图表产出测试。
- `tests/test_manifest.py`：manifest 写入/读取/关联测试。
- `tests/test_alignment_gates.py`：alignment gate 通过/失败行为测试。
- `tests/test_config_and_cli.py`：配置加载与 CLI 行为测试。
- `tests/test_conda.py`：环境相关检查测试。
- `tests/test_demo_no_spr_smoke.py`：`demo_no_spr_eval.py` 冒烟测试。
- `tests/test_demo_compare_smoke.py`：`demo_compare_eval.py` 冒烟测试。
- `tests/test_demo_ibdd_visualize_smoke.py`：可视化 demo 冒烟测试。
- `tests/test_demo_failed_mining_and_visualize_smoke.py`：批量挖掘+可视化冒烟测试。
- `tests/test_demo_freeze_pipeline_smoke.py`：一键冻结流程冒烟测试。

## 8. 主链路阅读顺序建议（从入门到细节）

1. `scripts/demo_no_spr_eval.py`
   - 看配置如何装配，主流程如何串起来。
2. `src/ofec_research/eval/no_spr.py`
   - 看 16QAM 调制、AWGN、硬判决、BER/FER 统计。
3. `src/ofec_research/ofec/encoder.py`
   - 看 OFEC 映射、双重保护和编码输出组织。
4. `src/ofec_research/ibdd/runner.py`
   - 看 row/col 迭代调度、状态统计、早停。
5. `src/ofec_research/component_code/*.py`
   - 看组件码后端接口与实现细节。

## 9. 说明

- 当前仓库已将 `artifacts/` 等运行产物从 Git 跟踪中移除，运行脚本会按配置实时生成。
- 若你只关注“无 CNN 主线”，优先阅读：
  - `demo_no_spr_eval.py`
  - `eval/no_spr.py`
  - `ofec/encoder.py`
  - `ibdd/runner.py`
