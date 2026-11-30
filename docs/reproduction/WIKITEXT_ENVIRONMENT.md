# WikiText 量化质量评估：环境准备

日期：2026-11-30。本次只准备环境、核对权重和下载数据；没有运行正式的 NLL / PPL 对比实验。

## 服务器路径

项目根目录为 `/home/aaa/CacheGen`。

| 内容 | 相对项目根目录的路径 |
| --- | --- |
| 原有模型实验 Python | `.venv/bin/python` |
| 独立数据处理 Python | `.local/wikitext-data-venv/bin/python` |
| WikiText 原始 Parquet | `.local/datasets/wikitext-103-raw-v1/` |
| 环境检查、安装日志及依赖锁定文件 | `.local/wikitext-preparation-20261130/` |

数据放在上述项目目录下，未放到 `/root/bayes-tmp` 缓存盘。文件迁移、镜像保存时需要核对平台是否包含该目录。

## 固定模型与依赖

- 模型：`mistral-community/Mistral-7B-v0.2`。
- revision：`80cf49b18de6354fd8a6d1e81c177dd830e05eea`。
- 继续使用既有 FP16 模型实验路径，不改变模型或权重加载方式。
- 三片 safetensors 文件的 SHA-256 与 `reports/mistral/20261125-delta-preparation/readiness.json` 中记录完全一致。
- 服务器 GPU 为 RTX 4090D 24 GB；Python 3.10.12、PyTorch 2.3.1+cu121、Transformers 4.42.3，CUDA 12.1 可用。
- 数据依赖独立安装：`numpy==1.26.4`、`pyarrow==17.0.0`、`datasets==2.21.0`、`huggingface-hub==0.26.2`。完整版本见 `data-requirements-lock.txt`。

主环境没有安装或升级这些数据依赖。后续可先用数据环境导出评估输入，再交给模型环境运行，避免把数据工具的依赖引入原有模型环境。

## 数据版本和划分

官方来源：[Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext)。配置为 `wikitext-103-raw-v1`，固定 revision 为 `b08601e04326c79dfdd32d625aee71d232d685c3`。

完整下载 train 两片、validation 一片、test 一片，共 315,466,397 字节。每片文件按照官方仓库 LFS SHA-256 校验；版本、文件大小及哈希记录在数据目录的 `source-manifest.json` 中。

预定用途：train 用于校准概率表，validation 用于选择量化配置，test 只报告最终结果。本次未从这些划分挑选实验样本，也未用它们拟合概率表或选择参数。

Parquet 中每一行是原始文本片段，不能把每行当作一篇长文档。后续需要按一级标题恢复文章边界，再固定上下文长度、真实后续文本的评估长度和取样规则。本次数据是公开 WikiText 原始集，不能称为已经找回论文使用的 62 篇 WikiText 上下文。

## 已进行的环境检查

- CUDA 可用，GPU 名称与显存识别正常。
- 固定 revision 的 tokenizer 可离线加载。
- 原有主环境和独立数据环境的依赖检查通过。
- 服务器上 3 项编码检查通过：完整字节字母表及尾块、CPU / GPU 量化数据往返一致性、低概率符号算术编码往返。日志为 `codec-smoke.log`。
- 模型权重只读取和校验；本次没有执行模型前向，也没有得到量化质量实验结果。

## 使用方式

模型实验仍使用原来的环境入口：

```bash
cd /home/aaa/CacheGen
source scripts/experiment-env.sh
"$CACHEGEN_PYTHON" -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

离线读取 WikiText Parquet：

```bash
cd /home/aaa/CacheGen
env -u PYTHONPATH .local/wikitext-data-venv/bin/python - <<'PY'
import pyarrow.parquet as pq
table = pq.read_table('.local/datasets/wikitext-103-raw-v1/validation-00000-of-00001.parquet')
print(table.schema)
print('rows:', table.num_rows)
PY
```

数据工具使用 `env -u PYTHONPATH`，避免继承模型环境入口注入的项目路径。模型和数据已离线可用；服务器原有的其他成员代理设置没有修改。安装依赖时仅在对应命令中移除了失效的代理变量；Hugging Face 原始文件经本地下载后传入服务器。

## 下一步边界

后续更新：已新增评估入口并启动首轮实验，固定协议和输出路径见 [WIKITEXT_QUALITY.md](WIKITEXT_QUALITY.md)。以下内容记录环境准备完成时的状态。

环境就绪不等于 WikiText 实验已经实现。后续仍需增加或核对 WikiText 评估入口：用同一真实后续文本比较原始 KV 和压缩 KV，报告按目标 token 加权的 NLL、ΔNLL、PPL，并固定切分和量化配置。PPL 应由汇总后的平均 token NLL 取指数，不直接平均各篇文档的 PPL。

本次没有启动该实验，也没有改变现有 LongChat 实验、网络策略或 PPT。
