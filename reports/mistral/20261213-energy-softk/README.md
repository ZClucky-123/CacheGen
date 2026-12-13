# CacheGen 系统优化与同码流质量校正

[两套实验驱动及复现说明](../../../tools/reproduction/) · [energy_softK 核心实现](../../../tools/reproduction/quality-night/centers.py) · [实测校准表](evidence/centers.pt)

2026-12-13 更新。先读 [12 页组内联合总结](CacheGen-系统与质量联合总结.docx)，讲解顺序见 [15 分钟大纲与答辩提示](PPT大纲与讲述提示.md)。

![四条研究分支](figures/00-roadmap.png)

## 怎么引用这两轮实验

| 证据 | 可以报告的结论 | 范围 |
|---|---|---|
| 同机 Y 独立消融 | 60 组 TTFT 中位数都下降，降幅中位数 31.26% | 同机只切换 CDF 策略，3,000 对回放 |
| 全规格历史对照 | 81 个 CacheGen 条件的 TTFT 中位数与 P95 都下降 | 两批各 12,594 条，GPU 实例不同 |
| 阶段 2 同机自适应 | 200 ms 时限下，75 次回放中超时由 72 次降至 16 次 | 原带宽轨迹，adaptive 策略 |
| 摊销模型 | 从零准备，第 13 次请求累计省时 | 4K 二档流水线、1 Gbps、同一前缀，依据平均时间推算 |
| 独立质量校正 | 冻结集原一档 4K ΔNLL 为 0.020898，未过门；energy_softK 为 0.014892，通过 | 保持一档传输字节，改变 K 的重构值。尚未合入默认路径 |
| 留出评估 | 4K、32-token 续写的配对差为 −0.000938，95% 区间跨零；2K 均值回升 | 留出集只测自然延续。三长度完整过门仅限冻结验收集 |

## 查数与复核

- [冻结质量门](evidence/quality.csv)、[主方法锁定记录](evidence/selection-locked.json)、[45 个候选](evidence/candidates.jsonl)、[逐文档配对](evidence/paired.jsonl)。
- [留出集及窗口](evidence/generalization.jsonl)、[问答变化](evidence/questions.jsonl)、[54 格时延](evidence/timing.jsonl)、[审计结果](evidence/audit.json)、[校准文件大小](evidence/tables.json)。
- [16,741 条原始观测](evidence/records.jsonl.gz) 含开发、验收、消融、问答和计时。正式时延筛选 phase=measure，排除预热。图中延迟为同批方法中位数之差。量化编号的概率表与接收端反量化校准表各有用途，后者为接收端预置成本。
- 4K 的 28.74% 以原一档相对 raw 的额外损失为分母。1.18% 以原一档平均 NLL 为分母。校准文件 18,877,008 B 覆盖多套候选表。首次部署开销另计。

图 01–06 复用已验收的系统实验图。Q01–Q03 为夜间实验图。[系统数据与依据](../20261212-shared-cdf/03-数据与依据/)　[夜间专项报告](CacheGen1-夜间质量校正实验报告.docx)。
