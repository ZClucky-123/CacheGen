# WikiText 扩大版量化质量实验

日期：2026-11-30。延续首轮的固定 Mistral FP16 权重和八种表示，扩大文章与目标文本覆盖，不使用本轮评估结果重新选择量化参数。

## 当前执行规模：一小时预算

用户随后要求约一小时内完成。原 500 篇任务主动停止，退出码 143 表示此次计划内停止。按原固定名单取前 180 篇，保留三窗口、两种长度、八方法和每块 512 个目标 token，共 8640 项；每种方法和长度评分 276480 个 token。已完成的 416 项结果复用，无基于质量的文章筛选。

当前结果目录：`.local/wikitext-full-20261130-1h/`；启动和日志目录：`.local/wikitext-full-20261130-1h-launch/`。`budget-amendment.json` 记录原计划、实际规模和结果复用。初步预计调整后约 50–55 分钟。以下保留原 500 篇计划和准备过程，500 篇输入名单仍完整保留。

当前任务续跑应使用 `--output .local/wikitext-full-20261130-1h --limit 180 --resume`，不要使用下文原 500 篇续跑命令。

当前 180 篇已全部完成：8640/8640 项，退出码 0；预算调整后运行 2979.5 秒（约 49 分 40 秒），复用调整前已完成的 416 项。归档、结果和分析见 [180 篇报告](../../reports/mistral/20261130-wikitext-180/README.md)。

如需从已准备好的 500 篇输入重新运行这 180 篇（使用新的输出目录，不添加 `--resume`）：

```bash
source scripts/experiment-env.sh
(cachegen_lock_gpu && "$CACHEGEN_PYTHON" -u tools/wikitext_full.py run \
  --cases .local/wikitext-full-20261130-inputs/cases.jsonl \
  --output .local/wikitext-180-new-run --limit 180)
```

## 数据与窗口

来源为固定版本 `Salesforce/wikitext` 的 `wikitext-103-raw-v1`。版本和四个 Parquet 的 SHA-256 复用环境准备清单。

先按一级标题恢复 train 文章（跨两片 Parquet 连续恢复），排除与 validation / test 同标题的文章及 train 内重复标题。对标题去除两端空白并转为小写，取 SHA-256 的整数值模 10 等于 0 的文章作为**仅用于评估的保留区**。保留区不得用于后续概率表校准、参数选择。

从保留区按原始顺序取前 500 篇不少于 5632 个模型 token 的文章。这是固定顺序的样本，不声称覆盖 WikiText-103 的全部文章。样本、源文件、模型版本和 token 窗口均写入清单。

每篇取三个目标块，起始 token 位置为：4096、`floor((4096 + 文章长度 - 512)/2)`、`文章长度 - 512`。每块包含 512 个真实后续 token；三块互不重叠。分别使用目标块前面的 1024、4096 个 token 作为上下文，因此两种上下文长度预测的是同一目标文本。上下文本身可能重叠。

总矩阵为 500 篇 × 3 个位置 × 2 种上下文长度 × 8 种方法 = 24,000 项；每种方法、每种长度评分 768,000 个目标 token。多个位置不作为独立文章计算置信区间。

## 方法与指标

八种方法：raw、uniform8、uniform4、公开 CacheGen 1/2/3、paper-r8-original、no-delta-r10。固定参数沿用之前 LongChat 验证集的选择。

评分复用原有 `Engine.nll`，最后一个上下文 token 会重算。第一篇的第一个窗口对两种长度分别核对完整前向与缓存评分，最大逐 token NLL 绝对误差超过 0.002 时停止。

保存逐 token NLL、ΔNLL 和逐层 KV 相对平方误差。汇总按目标 token 数加权，PPL 为汇总 NLL 的指数。额外报告：

- 按文章聚类重采样 1000 次所得平均 ΔNLL 的 95% bootstrap 区间，固定随机种子。
- 文档平均 ΔNLL 的 p95。
- 逐 token ΔNLL 的 p95、p99 和正值比例。

本轮是固定窗口的 KV 质量评估，不是完整 WikiText 标准语言模型 PPL。paper 两项只运行量化与重建，未拟合 WikiText CDF，也不报告其真实编码体积；不同方法没有匹配码率。平均损伤和尾部需要分别分析，不能仅凭平均 PPL 证明所有重要信息都保留。

## 服务器执行

根目录为 `/home/aaa/CacheGen`。数据准备：

```bash
env -u PYTHONPATH .local/wikitext-data-venv/bin/python tools/wikitext_full.py export \
  --source .local/datasets/wikitext-103-raw-v1 --output .local/wikitext-full-20261130-inputs
source scripts/experiment-env.sh
"$CACHEGEN_PYTHON" -u tools/wikitext_full.py select \
  --source .local/wikitext-full-20261130-inputs \
  --cases .local/wikitext-full-20261130-inputs/cases.jsonl --documents 500
```

数据目录和 cases 文件已存在时不要重复执行。服务器检查：

```bash
"$CACHEGEN_PYTHON" -m unittest discover -s tests -p 'test_wikitext*.py' -v
```

正式运行由 `.local/wikitext-full-20261130-launch/run.sh` 封装，通过 nohup 启动；该目录保存 `run.log`、`pid`、`exitcode`。结果目录是 `.local/wikitext-full-20261130/`，与旧的 20 篇、28 篇测试结果分开保存。

手工续跑时先确认 GPU 空闲，再执行：

```bash
source scripts/experiment-env.sh
(cachegen_lock_gpu && "$CACHEGEN_PYTHON" -u tools/wikitext_full.py run \
  --cases .local/wikitext-full-20261130-inputs/cases.jsonl \
  --output .local/wikitext-full-20261130 --resume)
```

续跑会核对协议、代码与数据指纹；已完成项跳过。逐项追加并同步结果文件，恢复时可保留并移除被中断的末尾不完整行。`complete.json`、完整行数、唯一项数和退出码共同用于验收。
