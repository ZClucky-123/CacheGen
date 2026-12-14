# CacheGen 实验驱动与复核入口

2026-12-14 新增[第一阶段及 E/C1/C2 复现与核验](joint/)，可从两个固定提交重建服务器启动包。以下为此前的 V2.1 和独立质量专项。

两套独立驱动均使用 `9c33697195c79370d7d2985fc6e6ab33cd7287c0` 作为被测代码。原始启动器保留了实验容器的路径、环境检查和 GPU 锁。驱动目录内的脚本参与指纹计算，新增分析脚本请放在目录外。

| 实验 | 核心实现 | 证据 |
|---|---|---|
| V2.1 三级联合补测 | [输入与任务](server-v21/study.py)、[分组编码与回放](server-v21/measure.py)、[调度与检查点](server-v21/run.py) | [系统报告和数据](../../reports/mistral/20261212-shared-cdf/) |
| 一档独立质量校正 | [校准和弱反量化](quality-night/centers.py)、[测量](quality-night/measure.py)、[开发集选择](quality-night/protocol.py)、[夜间调度](quality-night/night.py) | [联合总结与数据](../../reports/mistral/20261213-energy-softk/)、[实测校准表](../../reports/mistral/20261213-energy-softk/evidence/centers.pt) |

## 离线核验

在当前分支仓库根目录使用 Python 3.10 或更新版本。以下两项只读取本地文件，使用标准库。

```bash
python -B tools/reproduction/verify.py
python -B tools/reproduction/server-v21/run.py plan
```

第一项核对两份 SHA256SUMS、两套驱动总指纹和校准文件，并从压缩记录复算冻结集主方案的 ΔNLL 与同机 CDF 消融。第二项枚举预定矩阵。实际完成范围以报告中的 audit.json 为准。

## 在原规格容器复现

从当前分支根目录保存驱动的绝对路径。启动器要求另有一个干净的实验检出，位于 `/root/bayes-tmp/CacheGen-wire-series-6141277`，HEAD 为上述被测提交。虚拟环境位于 `/home/aaa/CacheGen/.venv`，其中包含原实验的离线 Mistral 快照、FastChat 和 CUDA 扩展。硬件为 4090 D、10 核等效 CPU、30 GiB 内存。先检查目标输出目录是否已有结果。

```bash
drivers="$PWD/tools/reproduction"
bash "$drivers/server-v21/launch.sh" smoke
bash "$drivers/server-v21/launch.sh" status
```

冒烟状态为 passed 且退出码为 0 后，运行 `bash "$drivers/server-v21/launch.sh" run`。结果保存在 `/root/bayes-tmp/course-v21-results`。运行预算决定备用模块覆盖范围。任务中断可用同一启动器的 `resume` 模式。

夜间校正在 GPU 空闲时单独运行 `bash "$drivers/quality-night/launch.sh" start`，用 `status` 查看进度。它会先校准、冒烟，随后自动选参并验收，结果保存在 `/root/bayes-tmp/quality-night-9c33697`。恢复已有任务时使用 `resume`。原始运行方式与样本切分见 [方案](quality-night/方案.md)。

## 使用已归档的校准表

先按 [tables.json](../../reports/mistral/20261213-energy-softk/evidence/tables.json) 校验，再按 `night.py` 的 `weights_only=True` 方式加载。表中含静态、尺度、能量三套偏移与尺度阈值。用 `alternatives()['energy_softK']` 选择验收前锁定的方案，在 `use_rule` 上下文中执行一档解码。校正改变 K 的重构值，保持原始一档载荷。默认系统路径继续使用原解码器。
