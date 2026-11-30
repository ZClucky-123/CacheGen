# WikiText KV 量化质量：首轮实验

本轮检查在真实后续文本上的量化损伤，保持原有 Mistral FP16 权重、固定 revision 和稳定执行配置。不是网络传输实验，也不是完整语料的标准语言模型 PPL 基准。

## 固定协议

- 来源为环境说明中固定版本的 `wikitext-103-raw-v1/test`，按一级标题恢复文章，二级标题仍保留在原文章中。
- 按来源顺序，取满足至少 4224 个模型 token 的前 20 篇文章；不足 20 篇时使用全部符合条件的文章，实际数量记录在协议中。
- 同一批文章分别取开头 1024、4096 个 token 作为上下文，紧接着的 128 个真实 token 作为目标。两种长度对应的目标位置不同，比较重点是同长度、同文章、同目标下各量化方法相对原始 KV 的变化。
- 方法为原始 KV、uniform8、uniform4、公开 CacheGen 1/2/3，以及 `paper-r8-original`、`no-delta-r10`。后两项直接使用原有量化及重建代码；参数来自之前 LongChat 验证选择，不在 WikiText 测试集上重新调优。
- paper 两项本轮只检验量化重建质量，没有在 WikiText 上校准共享 CDF，也没有测量其编码体积；不同方法不保证相同码率。
- 不对模型权重做重新量化或训练。本轮不运行 train / validation 调参。

## 指标和评分

复用 `Engine.nll`：重放最后一个上下文 token，并使用此前的 KV，依次对 128 个真实后续 token 做 teacher forcing。量化后的最后一个上下文 token 对应的 KV 不参与评分，而是重算。

第一篇额外使用完整无缓存前向核对评分位置；若逐 token NLL 最大绝对误差超过 0.002，则停止，不继续正式矩阵。

保存每个 token 的 NLL、相对原始 KV 的 ΔNLL，以及逐层 KV 相对平方误差。汇总 NLL 按目标 token 数加权；PPL 为汇总 NLL 的指数，PPL 比值为汇总 ΔNLL 的指数。逐 token 数据用于后续查看损伤分布和尾部，不能仅用总体均值断言所有重要信息都保留。

## 服务器命令

项目目录为 `/home/aaa/CacheGen`。先导出文章（独立数据环境）：

```bash
cd /home/aaa/CacheGen
env -u PYTHONPATH .local/wikitext-data-venv/bin/python tools/wikitext_quality.py export \
  --source .local/datasets/wikitext-103-raw-v1/test-00000-of-00001.parquet \
  --articles .local/datasets/wikitext-103-raw-v1/test-articles.jsonl
```

导出文件已存在时不要重复执行。服务器检查与首篇试跑：

```bash
source scripts/experiment-env.sh
"$CACHEGEN_PYTHON" -m unittest discover -s tests -p test_wikitext_quality.py -v
(cachegen_lock_gpu && "$CACHEGEN_PYTHON" -u tools/wikitext_quality.py run \
  --articles .local/datasets/wikitext-103-raw-v1/test-articles.jsonl \
  --output .local/wikitext-quality-20261130-smoke --documents 1 --smoke)
```

正式运行命令由服务器 `.local/wikitext-quality-20261130-launch/run-full.sh` 封装，并通过 nohup 启动。该目录保存 `full.log`、`full.pid`、`full.exitcode`；结果目录为 `.local/wikitext-quality-20261130/`。

输出目录必须不存在，避免混入旧实验。输出包括 `protocol.json`（版本、方法、样本与源码指纹）、`scoring-check.json`、逐项 `rows.jsonl`、`progress.json`、完成后的 `summary.json` 和 `complete.json`。完成与成功需要同时核对进度、完成记录和退出码。

本轮新增入口未提交或推送 GitHub，现有 LongChat 和优化实验未修改。
