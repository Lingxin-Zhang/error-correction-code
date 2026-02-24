# Long-Term Project Memory

## 固定工作流
- 采用分阶段交付：每次只推进一个子任务，先验收再进入下一步。
- 每个子任务必须有最小可运行验证与测试证据。
- 每次子任务收尾都更新 `README.md` 与 `PROJECT_LOG.md`。

## 命名与配置规则
- 核心仿真参数统一放在 `configs/*.yaml`，代码中禁止硬编码实验参数。
- 结果记录字段至少包含：`decoder_type`, `iter_num`, `snr_db`, `esn0_db`。
- 随机过程必须支持 `seed` 固定与复现实验。

## 研究边界
- 当前项目采用“研究版 OFEC”：先保证 eBCH + OFEC 拓扑 + iBDD 行为正确，标准细节后续补齐。

