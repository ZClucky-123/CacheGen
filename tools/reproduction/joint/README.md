# 第一阶段与 E/C1/C2 的复核

[实验报告与证据](../../../reports/mistral/20261214-joint/)与本目录配套。phase1 和 combined-ec 下的驱动保留实测版本。默认仓库的模型、量化参数和 TTFT 计时窗口保持原状。

## 在仓库根目录离线核验

使用 Python 3.10 或更新版本。以下命令无需模型或 GPU。

```bash
python -B tools/reproduction/joint/verify.py
```

逐条核对第一阶段的回放、原始与校正载荷、整块 KV 配对和记录覆盖。对 E、C1、C2 核对 680 条夜间共同参考，复算 189 格时延中位数、冻结质量门与 28 格动态对照。两个共享表版本逐回放检查首次携表、接收端初始状态、同块引用差额和传输计数。原版按每块独立传表核验。

## 重建两份启动包

从含 274ecfa 与 9c33697 两个提交的 Git 检出运行，指定仓库以外的全新目录。

```bash
python -B tools/reproduction/joint/prepare.py ../cachegen-rebuilt
```

脚本只从固定提交导出清单内的实验文件。基线数据来自仓库中的冻结批次，校正表复用之前归档的 centers.pt。corpus.py 从固定 TriviaQA 行重建第一阶段另选的多文档及问答输入。在联合快照中仅给 K 反量化增加一档专用入口，具体绑定与混合切档检查见 [joint_rule.py](combined-ec/joint_rule.py)。两包分别检查 253 和 380 个文件的原始 SHA-256。打包时间戳等外层属性可以不同。

## 云端复现

在独立的空目录解压对应的 tgz。实测启动器面向 Linux、单卡 RTX 4090 D、10 核配额和 30 GiB 容器，使用 /home/aaa/CacheGen 下的 Python 3.10 环境、离线模型快照、FastChat、CUDA 12.1 和已安装的 torchac_cuda。锁文件和结果目录由各自的 launch.sh 管理。

- 第一阶段先用 `bash phase1/launch.sh smoke`，查看 `bash phase1/launch.sh status`，通过后执行 `bash phase1/launch.sh start 8`。预算用尽时检查 checkpoint，按需用 resume 续跑。
- E/C1/C2 用 `bash combined-ec/launch.sh start` 一次启动，依次执行 joint、old、new。用 `bash combined-ec/launch.sh status` 看进度，故障排除后在原实例使用 resume。完成时应有 16,794 条正式观测与通过校验的结果包。GPU 复现需要单独安排服务器时间。
- 驱动目录中的共享函数保留历史版本。归档工具只做离线校验与装配，不会自动启动 GPU。
