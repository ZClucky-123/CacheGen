# CacheGen 全长实验运行手册

协议使用 [全长实验方案](full-length-experiment-design.md)。本轮从独立 worktree 加载固定提交 `274ecfaf80be252955b933cd54ccdd10d6c65cb3` 的 Mistral-7B FP16、LongChat、原问题后缀、`Engine` 和 q3/1536 流水线。实验适配器使用 `[layer, K/V, head, token, dim]` 布局，全长输入保留尾块。原 q3/1024 和 q1/1536 同样走固定提交里的流水线，整段 TEXT 沿用原版先重算上下文、再处理问题的路径。

## 交接验证状态

- 本机 RTX 4060 使用 SmolLM2 和固定提交的算术 CUDA Windows 桥接完成 7,901-token 验证。逐帧和合并发送均恢复了与原 q3 位模式完全一致的 FP16 KV，首 token 均为 9230。两臂各传输 43,200,932 字节，均在第二帧收全前开始恢复首帧。测试覆盖 221-token 尾帧及 GPU 拒绝内容损坏的子流。
- 本机通过 9 项新增针对性测试、80 项联合回归和固定 worktree 的 7 项动态协议测试。4090D 负责原生扩展、Mistral-7B 完整单篇、实际带宽及峰值显存预检。正式收益和团队服务器版对照留待实测。

## 4090D 环境与单篇预检

在 Linux 服务器的优化分支根目录运行。沿用服务器缓存的模型快照和原版依赖。必要时设置 `CACHEGEN_PYTHON`、`CUDA_HOME`、`HF_HOME`，让它们指向现有环境。

```bash
git fetch origin mini-repro-tinyllama
git worktree add --detach ../CacheGen-baseline-274ecfa 274ecfaf80be252955b933cd54ccdd10d6c65cb3
source scripts/experiment-env.sh
BASELINE="$(realpath ../CacheGen-baseline-274ecfa)"
OUT="$PWD/optimization/output/full-length-r01"
BUILD="$OUT/build"
mkdir -p "$BUILD"
export PYTHONPATH="$BUILD:$PYTHONPATH"

(
  cd "$BASELINE/LMCache/third_party/torchac_cuda"
  "$CACHEGEN_PYTHON" setup.py build_ext --build-lib "$BUILD" --build-temp "$BUILD/torchac"
)
"$CACHEGEN_PYTHON" LMCache/third_party/cachegen_optim_cuda/setup.py build_ext \
  --build-lib "$BUILD" --build-temp "$BUILD/optim"

"$CACHEGEN_PYTHON" -m optimization.full_length preflight --mode screen --output "$OUT/screen-matrix.json"
"$CACHEGEN_PYTHON" -m optimization.full_length preflight --mode fixed --output "$OUT/fixed-matrix-provisional.json"
"$CACHEGEN_PYTHON" -m optimization.full_length preflight --mode dynamic --compatibility \
  --output "$OUT/dynamic-matrix-provisional.json"

(
  cachegen_lock_gpu
  CACHEGEN_FULL_BASELINE="$BASELINE" "$CACHEGEN_PYTHON" -m unittest discover -s tests -p test_full_length_optimization.py -v
  "$CACHEGEN_PYTHON" -u -m optimization.full_length screen --baseline "$BASELINE" --ids 20 --output "$OUT/pilot-screen"
)
```

单篇筛选预检应有 64 条计时记录。核对 `status.json`、`records.jsonl` 和 `quality.jsonl`，确认应用帧覆盖全文、尾块长度正确、所有同 q3 路线完整 FP16 KV 位模式与首 token 对齐。检查 Huffman 两个发送臂的 wire、帧顺序、首次恢复、暂存及在途峰值。用 Mistral 实际分配峰值及相对起始分配的增量检查 24 GB 显存余量。验证四档实际 goodput、探测样本、接收端模型重算和首 token 时点。原版 pickle 路径单独核对已加载的算术扩展与基线版本。

## 筛选与正式运行

```bash
(
  cachegen_lock_gpu
  "$CACHEGEN_PYTHON" -u -m optimization.full_length screen --baseline "$BASELINE" --output "$OUT/screen"
)
"$CACHEGEN_PYTHON" -m optimization.full_length freeze --screen-run "$OUT/screen" --output "$OUT/frozen.json"

(
  cachegen_lock_gpu
  "$CACHEGEN_PYTHON" -u -m optimization.full_length team-merge --baseline "$BASELINE" \
    --frozen "$OUT/frozen.json" --output "$OUT/team-merge"
  "$CACHEGEN_PYTHON" -u -m optimization.full_length fixed --baseline "$BASELINE" \
    --frozen "$OUT/frozen.json" --ids 0 --output "$OUT/pilot-fixed"
  "$CACHEGEN_PYTHON" -u -m optimization.full_length fixed --baseline "$BASELINE" \
    --frozen "$OUT/frozen.json" --output "$OUT/fixed"
)
```

筛选使用 ID 20–25，共 384 条。Huffman、`ac_count` 和 `fixed_bits` 使用共同的 256-token 应用帧，Huffman 同一帧内每条通道子流至多覆盖 128 token。紧凑算术对照复用 q3/1536 的 CDF、缩放值和算术子流。发送层用同一个网络序长度前缀、64 KiB pacing 量子和接收队列容量 1；合并组最多 192 MiB，发送暂存最多 64 KiB，应用在途字节限额 256 MiB。筛选中入选的团队路线另跑同码流合并对照。筛选优先关注 3 Gbps，新增候选需达到相对合格团队路线的配对中位降幅约 10%，且六篇中至少四篇较快。正式固定按冻结配置去重，实际臂数以矩阵文件为准。

可用 `explore --baseline "$BASELINE" --output "$OUT/explore"` 在 ID 26–29 复查候选，冻结入口使用 ID 20–25 的筛选记录。

```bash
(
  cachegen_lock_gpu
  "$CACHEGEN_PYTHON" -u -m optimization.full_length dynamic --baseline "$BASELINE" \
    --frozen "$OUT/frozen.json" --compatibility --ids 0 --output "$OUT/pilot-dynamic"
  "$CACHEGEN_PYTHON" -u -m optimization.full_length dynamic --baseline "$BASELINE" \
    --frozen "$OUT/frozen.json" --compatibility --output "$OUT/dynamic-controls"
)
```

墙钟限速器统一使用请求计时原点。升速和降速各有两个起始相位，每 125 ms 切换，最后一档持续到请求结束。墙钟臂共用 1 MiB 探测，计入 TTFT。带 `--compatibility` 的批次另跑固定提交的 1536-token 按块带宽和历史选择，对应独立条件。历史选择器仅用于明确标识的历史对照。动态单篇预检检查墙钟变速、相位、探测计时和两种历史路径。

默认动态批次先测固定臂。若 `summary.json` 的 `oracle` 显示任一墙钟条件 `once_warranted=true`，可以执行一次选择臂。门槛为事后 TEXT/KV 逐请求参照相对最快固定控制 P90 降低至少 10%，或 1 秒达标率高出至少 10 个百分点。一次选择规则使用筛选期间独立执行、与动态同为 1 MiB 的完成探测速度冻结阈值。准入失败、缺失切换点或反馈无效均走整段 TEXT。

```bash
(
  cachegen_lock_gpu
  "$CACHEGEN_PYTHON" -u -m optimization.full_length dynamic --baseline "$BASELINE" \
    --frozen "$OUT/frozen.json" --control-run "$OUT/dynamic-controls" \
    --once --ids 0 --output "$OUT/pilot-once"
  "$CACHEGEN_PYTHON" -u -m optimization.full_length dynamic --baseline "$BASELINE" \
    --frozen "$OUT/frozen.json" --control-run "$OUT/dynamic-controls" \
    --once --output "$OUT/dynamic-once"
)
```

一次选择预检检查完整反馈下的 KV 和 TEXT 分流、无效反馈回退、选择次数及开销。若冻结结果没有合格切换点，记录该条件，保留固定臂结论。

## 产物与判读

- `run_meta.json` 和 `config.json` 保存源码工作树、基线、方案、数据指纹、软件和实际载入的扩展路径及指纹。团队实测版本另有资料时，用 `--team-manifest` 提供含 `commit`、`patches`、`extension_sha256`、`geometry`、`result_paths` 的 JSON。输出会记录缺失字段。此入口中的团队双方案行代表当前执行环境的本地实现，服务器历史实测版由清单单独标识。
- `preparation-*.json` 保存源端 prefill、分帧准备和 CPU 包大小。原提交的准备函数将编码与封包合计。新编码单列封包时间，紧凑算术封包重用已编码的原版包。`screen-probes-*.json` 保存 TTFT 外的冻结样本。
- `records.jsonl` 保存逐请求 TTFT、首 token、wire、goodput 和恢复观测。新传输保存发送阻塞、帧时序、CPU 恢复耗时、CUDA 流跨度、显存与缓冲。CUDA 流跨度包括潜在空闲，阶段重叠以墙钟 TTFT 为准。兼容和原版路径保留各自可观测字段。
- `raw.jsonl` 和 `quality.jsonl` 保存原问题答案指标及以 raw 答案 token 为目标的条件 NLL。自然续写取同文末尾 32 tokens，以同一前缀重新计算前缀最后一个 token，基于 raw 和各恢复 KV 评分。逐请求 ΔNLL ≤ 0.02 为质量通过。同 q3 计时重复复用完整 KV 和首 token 一致性已核验的质量。
- `errors.jsonl` 保存失败，`status.json` 保存完整性。`paired.json` 与 `summary.json` 保存逐篇中位数配对、P50/P90、胜出数、1 秒 SLO 和质量与 SLO 同时通过数。失败或质量越线保留在对应分母。失败文档置于任意有限延迟之后，百分位落到失败文档时以空值显示。动态另存 `oracle.json`。
