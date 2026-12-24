# 动态专家、整模推理与多机运行

在仓库根目录运行，环境要求见 [TileScale 安装指南](../../../../docs/get_started/TileScale.md)。原生计划使用 SAIL PPU 15、HGGC、TileLang 和支持 PCCL 的 PyTorch。以下新接口需要显式调用，原有固定路由、TP8 和 MegaMoE 的默认调度保持不变。

```sh
export PYTHONPATH="$PWD:$PYTHONPATH"
d=examples/ppu/fusion/distributed
torchrun --standalone --nproc-per-node=8 "$d/run_dynamic.py" --samples 100
torchrun --standalone --nproc-per-node=8 "$d/run_dynamic.py" --shape 64 4 4 1024 512 --samples 300
torchrun --standalone --nproc-per-node=8 "$d/run_dynamic.py" --case ep --shape 256 8 16 2048 768
```

## 一张 Graph 内更换专家

[run_dynamic.py](run_dynamic.py) 的五个维度依次是每卡输入行数 M、TopK、本地专家数 E、隐藏维度 H、每个本地专家的中间维度 I。下面的张量都在当前 PPU 上连续存放。

```python
from tilescale.ppu.kernels.native.dynamic import DynamicMoE
from tilescale.ppu.runtime import DistributedContext

with DistributedContext(group=group) as ctx:
    plan = DynamicMoE(ctx, M, top_k, E, H, I, mode="ep", precision="mxfp8")
    y = plan(x, ids, scores, w1, w2).clone()
```

| 输入 | 布局 |
| --- | --- |
| x | BF16 [M,H] |
| ids、scores | int64 和 FP32 [M,TopK]。-1 表示屏蔽。重复选择按独立槽位累计。分数由调用方归一化 |
| w1 | BF16 [E,2I,H]，按输出维拼接 gate 和 up |
| w2 | BF16 [E,H,I] |

- `ep` 按组内 rank 连续分配专家。有效 ID 在 [0, E × 卡数) 内。每个来源拥有独立的接收槽位。设备按当前 ID 分桶，分组执行 SwiGLU 的两层投影并按原槽位返回。输出 [M,H]。
- `ar` 和 `rs` 将每个专家的中间维分散到各卡。每卡传入相同的 x、ids、scores，ID 在 [0,E) 内。归约内核在 FP32 中合并各卡部分和及 TopK 加权结果。`ar` 返回全量输出，`rs` 只取本卡连续行，M 须能被卡数整除。
- H 和 I 是 64 的倍数，E 在 1 至 1024 之间。越界 ID 会被屏蔽。Graph 回放前原地更新输入、ID 或分数，保持形状、地址、流和上下文有效。结果复用计划的缓冲区，需保留时请复制。
- [DynamicMoE](../../../../tilescale/ppu/kernels/native/dynamic.py) 以最坏分布预留空间。设 S 为 M × TopK，EP 再乘卡数。接收端最多预留 min(S, ceil(S/64) + E − 1) 个 64 行 tile。MXFP8 的两条路径均在分组矩阵乘前跳过整块空 tile。BF16 仍使用原有固定网格计算，返回时跳过无效行。路由不变且在意峰值内存时可用 [PipelinedExperts](native.md)。
- `bf16` 直接发送激活。`mxfp8` 在分发内核内计算缩放并写入对端，每 32 个 BF16 元素使用 32 个 E4M3 字节和 1 个缩放字节，接收端恢复为 BF16。`prepacked` 每次另起量化内核后分发。脚本逐字节核对两条低精度路径的有效载荷，检查失衡、空来源、重复专家、全屏蔽和恢复后的输出。计时包含分桶、收发、两层投影和合并，不含路由网络、捕图和编译。
- 单 token 的残差和路由已在各卡复制时，可以使用 `ReplicatedDecode(ctx, top_k, E, H, I)`。此路径由专家所在卡计算两次矩阵向量乘，每卡按 ID 从对端读取结果并加权。输入数值与路由须在各卡一致。

## 单独测量 MXFP8 分发和完整专家层

[benchmark_mxfp8.py](benchmark_mxfp8.py) 在同一台机器上交错回放两条 Graph。两条路径都在当前设备上按新的专家 ID 分桶，跳过空的 64 行计算块。每轮在计时前原地更换激活、路由 ID 和分数，逐字节检查有效槽位的 E4M3 数据与缩放，并核对专家编号和整层输出。每个样本取最慢 rank 的耗时。每轮分别报告 P50 和 P95，单位为微秒。

```sh
for order in "" "--reverse"; do
  torchrun --standalone --nproc-per-node=8 --numa-binding=exclusive \
    "$d/benchmark_mxfp8.py" --rounds 5 --samples 500 $order \
    --shape 256 8 16 2048 768 --shape 256 6 8 2048 1408 --shape 512 8 16 2048 768
done
torchrun --standalone --nproc-per-node=8 --numa-binding=exclusive \
  "$d/benchmark_mxfp8.py" --ready --rounds 5 --samples 300 \
  --shape 256 8 16 2048 768 --shape 256 6 8 2048 1408 --shape 512 8 16 2048 768
```

| 输出中的 scope | 对照路径 prepacked 的计时范围 |
| --- | --- |
| `dispatch` | 重置接收标记、单独量化、同步和分发 |
| `ready` | 使用已打包的输入，排除量化时间，保留重置、同步和分发 |
| `layer` | 完整 EP，从 BF16 输入到加权输出，始终包含量化、分发和专家计算 |

`mxfp8` 在三种对照中均从 BF16 开始。大批量时，每个线程块处理同一行的 1024 或 2048 个通道，每四个线程计算一组缩放。内核复用寄存器中的量化值，把连续的缩放字节一并写给各目标槽位。重复专家仍占独立槽位。该路径要求 M 至少为 64，TopK 至少为 4，H 是 1024 的倍数，输入首地址按 16 字节对齐，网格不超过预留的记录容量。其他情况继续按每个路由槽位分发。

`--reverse` 交换工作区分配和捕图顺序。比较两种顺序下的逐轮结果，分别统计较快的轮数与各轮分位数的中位数。性能采样不含路由网络、编译和捕图。大尺寸时先确认对称内存足以容纳两份执行计划。

## 对端原语和内核计时

[Mailbox](../../../../tilescale/ppu/kernels/native/peer.py) 使用组内 rank 和对称地址映射。每个收件箱同一时刻只允许一个写者。调用 `put_nbi` 或 `get_nbi` 后保留本地张量，`quiet` 将调用流排在传输流之后。`put_signal` 在数据写完后用 release 发布单调增加的正整数，接收方用 `wait_until` 取得对应信号。所有成员按同一顺序调用 `team_sync` 再复用空间。设备端可用 `device_header()` 定位 [peer.h](../../../../tilescale/ppu/kernels/native/peer.h)。这些操作依赖可直接访问的映射，使用 CTA 协作读写和系统级原子操作。没有映射的跨机通信请用下方进程组版本。

```sh
torchrun --standalone --nproc-per-node=8 "$d/run_dynamic.py" --trace /tmp/tilescale-traces
# 已配置 sailSHMEM 时，在同机八卡上指定映射后端
torchrun --standalone --nproc-per-node=8 "$d/run_dynamic.py" --backend sailshmem --shape 16 2 4 512 256
```

[KernelIntervals](../../../../tilescale/ppu/profiler/intervals.py) 按阶段和 CTA 记录最后一次执行的 clock64 起止值。每卡分别生成 Chrome Trace JSON，可用 Perfetto 打开。当前覆盖分发、分桶、解包、返回和归约。事件内保留周期数，时间按设备报告频率换算。不同设备的时钟没有校准，不能用跨卡时间差估算隐藏率。采样会增加同步开销，性能对照时关闭 `--trace`。

## Qwen3 真实权重推理

安装 safetensors，将官方 BF16 配置和完整的 Hugging Face 格式权重放入本地模型目录。MoE 使用分专家的 gate、up 和 down 权重。支持标准 RoPE、无偏置的 Qwen3 Dense 和每层均为稀疏专家的 Qwen3 MoE。每个进程只把本卡权重分片及复制参数放入设备。

```sh
torchrun --standalone --nproc-per-node=8 "$d/qwen3_inference.py" /models/Qwen3-0.6B --steps 8 --rounds 10
torchrun --standalone --nproc-per-node=8 "$d/qwen3_inference.py" /models/Qwen3-30B-A3B --steps 8 --rounds 10
```

[qwen3_inference.py](qwen3_inference.py) 接收 `--prompt` 后的一串 token ID。单请求贪心解码，使用每层 KV Cache，固定生成步数。比较两条使用相同权重、分头注意力和位置编码的实现。PyTorch 参考采用 FP32 集合归约和按选中专家索引的批量矩阵乘。TileScale 采用对端归约、动态 EP 预填充和复制输入的解码路径。脚本检查逐步 token 一致和 logits 余弦相似度，重复运行还检查输出稳定性。

预热后交错测量两个版本。TTFT 包含预填充和第一次选词，TPOT 为后续逐 token 延迟，均报告最慢 rank 的 P50、P95，单位为微秒。吞吐为生成长度除以整次请求耗时中位数。排除了读盘、编译、分词和网络服务，不代表并发服务性能。

## 多机通信和流水线

[run_cluster.py](run_cluster.py) 通过进程组运行 AG、RS、EP 往返、路由 MLP、变长 Attention 和 PP×TP。每台机器运行相同命令，分别设置 NODE_RANK 为 0、1，MASTER_ADDR 和 MASTER_PORT 指向第一台的 rendezvous 服务。

```sh
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  "$d/run_cluster.py" --require-hosts 2 --stages 2 --microbatch 2 --samples 100
torchrun --standalone --nproc-per-node=4 "$d/run_cluster.py" --cpu --samples 3
```

[PackedAttention](../../../../tilescale/ppu/kernels/sp/packed.py) 按序列分别收集各卡连续分片的长度。传入去除填充后的 [tokens,heads,dim]。允许空分片，因果偏移由同一序列在前面各卡的长度之和确定。修改长度需重建计划。

[Pipeline](../../../../tilescale/ppu/runtime/pipeline.py) 将连续 rank 编成 TP 组，跨阶段按相同局部编号传输微批。各阶段保持张量形状及类型，最后一个阶段返回拼接输出。案例在每阶段运行注意力、残差和 SwiGLU，并与完整权重的串行计算核对。CPU 模式只验证 Gloo 通信与数值。

### 双机路由 MLP 与 MXFP8

在上面的 `run_cluster.py` 命令中加上 `--planned-mlp` 可同时测原有 BF16、固定路由 BF16 和固定路由 MXFP8。三者对照按专家编号直接索引全量权重的结果。PPU 上需要 HGGC。CPU 模式使用 Gloo 和 PyTorch，便于检查跨进程的行顺序和空专家。

[RoutedMLP](../../../../tilescale/ppu/kernels/ep/routed.py) 在同一进程组上集体建计划。每卡持有连续 E 个专家，传入本地 BF16 权重 `up[E,H,I]` 和 `down[E,I,H]`。输入 `x[M,H]` 为连续 BF16，`scores[M,TopK]` 为连续 FP32。所有 rank 使用相同的精度和专家形状。

```python
from tilescale.ppu.collectives import dispatch_plan
from tilescale.ppu.kernels.ep.routed import RoutedMLP

plan = dispatch_plan(ids, num_experts, group)
layer = RoutedMLP(plan, up, down, precision="mxfp8")
y = layer(x, scores)
```

计划记录发送、按专家分组、回传和恢复顺序。专家收到的行数相等时使用批量矩阵乘，否则按各专家实际行数分段。两次投影之间应用 SiLU，返回时以 FP32 累加各路得分加权的输出。更换专家 ID 需要重建计划。Graph 回放前可原地更新激活和分数。

- `bf16` 直接传输。小消息优先试这个版本，避免量化开销。
- `mxfp8` 要求 H 为 32 的倍数。分发和回传都按 32 个 E4M3 字节加 1 个 E8M0 缩放字节编码，接收时恢复数值。两次投影仍用 BF16。压缩有损，部署前应使用目标模型评估精度。
- 两种精度按相同规则选通信方式。各卡输入行数和接收行数分别相同，且收集全组回传数据所需空间不超过 256 KiB 时，用 AllGather 直接收集激活和按专家排列的结果。其他情况每个方向一次 AllToAllV。通信中不需要跨机映射显存。

[benchmark_routed.py](benchmark_routed.py) 在每个样本前同步，交错运行三条路径，每个样本取最慢 rank。以下命令在两台机器上分别执行。每行 shape 依次为 M、TopK、每卡专家数、H、I。去掉 `--graph` 可测普通执行，添加 `--skew` 可测非均匀路由。

```sh
for order in "" "--reverse"; do
  torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" --numa-binding=exclusive \
    "$d/benchmark_routed.py" --graph --require-hosts 2 --rounds 3 --samples 300 $order \
    --shape 32 2 2 128 128 --shape 256 8 4 2048 768 \
    --shape 512 8 4 4096 1024 --shape 1024 8 4 4096 768
done
```

每轮更换输入、分数，并核对输出。报告中的 `max_relative_l2` 为各 rank 相对原 BF16 输出的 L2 误差最大值。此合成用例要求该值小于 7%。计时涵盖量化、两次通信、两次投影、激活和加权合并，不含路由网络、建计划、编译和捕图。比较各轮 P50、P95 的中位数，并检查逐轮波动。

## 回归对照

将 `BASE` 指向可信且接口兼容的旧版代码根目录。两次测量交换分配和捕图顺序，分别记录同一输入与权重布局下的最慢 rank 延迟。

```sh
for order in "" "--reverse"; do
  torchrun --standalone --nproc-per-node=8 --numa-binding=exclusive \
    "$d/benchmark_models.py" --control "$BASE" --regression $order --rounds 5 --samples 1000
done
```

覆盖 10 项 GEMM + AR、3 项固定路由 EP 和 2 项 Indexed GEMM。两个版本共享编译器和运行环境，各自从源码加载原生实现。对每个尺寸分别汇总各轮 P50、P95 中位数。
