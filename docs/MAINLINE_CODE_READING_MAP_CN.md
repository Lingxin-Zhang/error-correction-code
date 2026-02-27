# 主链路代码阅读地图（函数级调用图）

目标：帮助你从 `demo_no_spr_eval.py` 一路跟到 `ComponentCode.bdd_decode()`，快速定位主链路关键函数与数据流。

## 1. 一图看主链路（函数调用）

```mermaid
flowchart TD
    A[scripts/demo_no_spr_eval.py::main] --> B[load_app_config]
    A --> C[build_component_code]
    A --> D[run_no_spr_sweep]

    D --> E[OFECEncoder.encode]
    D --> F[_bits_to_16qam_symbols]
    D --> G[_add_awgn]
    D --> H[_hard_demod_16qam]
    D --> I[IBDDRunner.run]

    I --> J[row pass: for r in B]
    I --> K[col pass: for c in N]
    J --> L[component_code.bdd_decode]
    K --> L

    D --> M[compute_ber]
    A --> N[export_no_spr_results]
```

## 2. 入口到核心调用的“逐步展开”

### Step A: 脚本入口组装参数
- 文件：`scripts/demo_no_spr_eval.py`
- 主函数：`main()`
- 关键调用：
  - `load_app_config(config_path)`：读取 `configs/default.yaml`
  - `build_component_code(ComponentCodeConfig(...))`：构建组件码后端
  - `run_no_spr_sweep(eval_config, ofec_config, component_code)`：进入主评测

### Step B: 主评测 run_no_spr_sweep
- 文件：`src/ofec_research/eval/no_spr.py`
- 函数：`run_no_spr_sweep(...)`
- 外层循环：`for snr_db in snr_db_list`
- 内层循环：`for frame_idx in range(max_frames)`
- 每帧固定执行：
  1. `OFECEncoder.encode(info)`：构造 OFEC 编码块
  2. `_bits_to_16qam_symbols(tx_bits)`：16QAM 调制
  3. `_add_awgn(tx_symbols, snr_db)`：加噪
  4. `_hard_demod_16qam(rx_symbols)`：硬判决解调
  5. `IBDDRunner.run(encoded_block, config, initial_hard_bits)`：iBDD 解码
  6. `compute_ber(...)`：统计 pre/post BER

### Step C: iBDD 主循环进入 bdd_decode
- 文件：`src/ofec_research/ibdd/runner.py`
- 函数：`IBDDRunner.run(...)`
- 每轮迭代（`iter_num`）包含两个 pass：
  - `row pass`：对每一行组件码字调用一次 `component_code.bdd_decode(cw)`
  - `col pass`：对每一列组件码字调用一次 `component_code.bdd_decode(cw)`

因此，单轮 `bdd_decode()` 调用次数为：
- `B + N`

默认 `B=16, N=128` 时：
- 每轮调用 `144` 次
- 若执行 `executed_iters` 轮，则每帧调用 `144 * executed_iters` 次

## 3. 主链路数据形状（默认 B=16, N=128）

- `info`: `uint8[B, N]` -> `16 x 128`
- `encoded.info_bits_matrix`: `uint8[B, N]`
- `tx_bits = info_bits_matrix.reshape(-1)`: `2048`
- 16QAM 每符号 4 bit，`tx_symbols` 长度：`2048 / 4 = 512`
- `rx_bits` 解调后 reshape 回：`uint8[16, 128]`
- `ibdd_result.hard_bits_after`: `uint8[16, 128]`

## 4. 关键代码定位（建议阅读顺序）

1. `scripts/demo_no_spr_eval.py::main`
2. `src/ofec_research/eval/no_spr.py::run_no_spr_sweep`
3. `src/ofec_research/ofec/encoder.py::OFECEncoder.encode`
4. `src/ofec_research/ibdd/runner.py::IBDDRunner.run`
5. `src/ofec_research/component_code/base.py::ComponentCode.bdd_decode`
6. 实际后端实现：
   - `src/ofec_research/component_code/real_ebch.py`
   - `src/ofec_research/component_code/placeholder_ebch.py`

## 5. 断点建议（调试最省时间）

- 断点 1：`demo_no_spr_eval.py` 调用 `run_no_spr_sweep(...)` 前  
  目的：确认配置加载与 backend 选择是否正确。

- 断点 2：`no_spr.py` 内 `encoded = encoder.encode(info)` 后  
  目的：确认 OFEC 输入矩阵和编码块结构。

- 断点 3：`no_spr.py` 内 `ibdd_result = runner.run(...)` 前后  
  目的：确认 iBDD 输入输出差异（pre/post error）。

- 断点 4：`ibdd/runner.py` 中 `decoded, status, _, _ = self.component_code.bdd_decode(cw)`  
  目的：观察每次 BDD 的状态（`valid_codeword/corrected/decode_failure`）。

## 6. 你最关心的问题：到底哪里调用了 bdd_decode？

唯一核心入口在：
- `src/ofec_research/ibdd/runner.py`
  - row pass 中调用一次/行
  - col pass 中调用一次/列

也就是说：
- `demo_no_spr_eval.py` 不直接调用 `bdd_decode`
- `run_no_spr_sweep` 也不直接调用 `bdd_decode`
- 真正调用发生在 `IBDDRunner.run` 内部循环中
