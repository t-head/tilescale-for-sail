# SAIL PPU 原生通算融合

这些接口通过 [native](../../../../tilescale/ppu/kernels/native/) 单独导入。已有的 TP8、MegaMoE 与通用 PyTorch 流水线保持原来的调度。新实现面向推理前向，使用 SAIL PPU 15、HGGC、TileLang 和 PyTorch 的 PCCL 进程组。请先阅读[环境配置](../../../../docs/get_started/TileScale.md)。

## 复现与选路

每个进程绑定一张 PPU。在仓库根目录执行以下命令，示例数据适用于 2、4、8 卡。

```sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
d=examples/ppu/fusion/distributed
torchrun --standalone --nproc-per-node=8 "$d/run_native.py" --graph --samples 150
torchrun --standalone --nproc-per-node=2 "$d/run_native.py" --case tp --graph
torchrun --standalone --nproc-per-node=8 "$d/run_native.py" --case ar --backend sailshmem --samples 100
```

`--case` 可选 `ar`、`tp`、`ep`、`fp8`、`sp` 或 `all`。数值对照在计时前执行。`--graph` 额外检查归约、投影、低精度和专家计划，在回放间改变输入或路由分数。SP 用例在 Eager 下验证。样本数大于零时报告独立 AllReduce 和 GEMM + AllReduce 的 Eager 耗时，单位为微秒。每个样本取最慢 rank，包含主机提交和流完成时间。

```python
from tilescale.ppu.kernels.native.reduce import AllReduce
from tilescale.ppu.runtime import DistributedContext

# x 为当前 PPU 上连续的 BF16 矩阵。所有 rank 使用相同形状。
with DistributedContext(group=tp_group) as ctx:
    plan = AllReduce(ctx, *x.shape)
    timings = plan.calibrate(x, samples=100, rounds=3)
    y = plan(x).clone()
```

- 初始路径为 PCCL。校准先比较 FP32 归约后舍入的参考值，任一 rank 超出容差都会拒绝候选。随后交错计时，取各轮 P50 和 P95 的中位数。默认只有 P50 改善超过 1% 且 P95 未上升才替换基线。选择保留在该计划中，换形状、拓扑、数据分布或 SDK 后应重新测量。此筛选针对当前样本。
- `policy.Link.fit` 用两次单链路的字节数和微秒耗时估算启动成本与带宽。可向 `calibrate` 传入按路径名索引的 `links` 映射，按卡数、通信量和阶段数排列候选，最终仍用实测选择。
- One-shot 从所有卡拉取输入。Two-shot 按 256 元素条带划分归约所有权并回写每张卡。行数可整除组大小时还会比较 RS + AG。同机 IPC 上比较 DMA，sailSHMEM 会话上比较注册缓冲区的 get。切换映射后端需要重新创建上下文，不能在捕图期间切换。
- `hierarchical_sum(x, local, column)` 按本机 ReduceScatter、同一局部编号跨机 AllReduce、本机 AllGather 执行。调用方提前创建正交的进程组，本机组大小必须相等且整除行数。已有全组映射时也可以向 `AllReduce` 传入 `hierarchy=(local,column)` 加入对照。

## 八卡 BF16 快速路径

这三个计划均为显式调用，输入和权重在当前卡上连续存放。构造计划后在同一流上调用，返回值复用工作区。

| 导入模块（相对于 `tilescale.ppu.kernels.native`） | 构造和调用 | 约束 |
| --- | --- | --- |
| `ar8` | `GemmAllReduce8(ctx, M, N, K)(x, w)` | 八卡，输入 [M,K]、权重 [N,K]，M、N、K 分别按 64、512、32 对齐 |
| `grouped` | `IndexedGemm(ids, E, N, K)(x, w)` | 本卡 ids 为 [M]，权重 [E,N,K]，N、K 分别按 64、32 对齐 |
| `pipeline` | `PipelinedExperts(ctx, ids, E, H, I, capacity=1024)(x, w1, w2, scores)` | 八卡，ids 和 FP32 分数为 [M,top_k]，权重 [E,2I,H] 和 [E,H,I]，H、I 按 64 对齐 |

实际使用时保留计划对象，重复调用以摊销初始化。捕图和回放期间也要保留它。本地 Grouped GEMM 直接按索引读取和写回原始行。

GEMM + AR 的 `8b-down`、`32b-down` 和 `8b-prefill` 先用 `torch.mm` 写入本卡对称缓冲区，再由 HGGC 内核从八卡拉取各自负责的部分和。每个线程用 FP32 累加四个 BF16 元素，写回所有卡。末尾的同步保证读写完成后才复用缓冲区。默认权重为连续的 [N,K]。当 `GemmAllReduce8.supports_kn(M, N, K)` 返回真时，还可在构造时传 `weight_kn=True`，调用时传连续的 [K,N]。在捕图前完成权重排布。

`32b-1k` 和 `8b-2k` 使用连续 [N,K] 权重和同一块预分配的结果缓冲区。先计算前 7/8 行并发起异步原地 PCCL AllReduce，再计算最后 1/8 行并发起第二次归约。两次操作都使用上下文的进程组，返回前等待两次归约，省去拼接输出的开销。只有这两种实测形状启用该调度。其余形状使用 TileLang 直接投影到归约卡，M=128 且 K 为 64 的倍数或 M=512 时按行分片，其余按列分片。

EP 在每个容量分块内跨来源合并同一专家的行，按当前卡实际分配的 tile 数启动计算。默认按所有卡最大填充行数选路，少于 1536 行时整批计算，否则分两批。可通过构造参数 `splits=1` 或 `splits=2` 指定。某卡只有一个 tile 时该卡直接计算。用 `plan(x, w1, w2, scores, overlap=False)` 可按相同分块串行运行。

- H 小于 2048 时每个 tile 有 32 行。双流把第二批取数与第一批计算重叠，再把第一批回传与第二批计算重叠。并发传输最多使用 32 个线程块。
- H 至少为 2048 时每个 tile 有 64 行。按 I 选择首批大小，使第一层约有 120 个线程块，首批最多占一半。第二批取数最多用 80 个线程块，与首批第一层计算重叠。两批激活连续存放，第二层每个线程块将 64 × 64 的输出暂存在共享内存，再按路由编码直接写入来源卡的 TopK 槽，跳过掩码和填充行。单批和双流均使用直接回写。`overlap=False` 默认将两批串行执行，并单独回传。增加 `fuse_return=True` 可在保留直接回写时单独测量串行取数。

双流能隐藏部分收发时间，额外的分块和提交开销也会影响端到端耗时。建议在目标负载下对照 `single`、`serial` 和 `native` 三条路径。

### 性能复现

```sh
torchrun --standalone --nproc-per-node=8 --numa-binding=exclusive \
  examples/ppu/fusion/distributed/benchmark_native.py --rounds 3 --samples 300
```

可指定 `--case ar`、`--case grouped` 或 `--case ep`。脚本先校验 Eager 和 Graph 输出，再对每种模式交错采样。每条 `RESULT` 记录一轮最慢 rank 的 P50 和 P95，包含主机提交与等待完成，单位为微秒。`previous` 使用仓内保留的原生实现，其他对照包括 PCCL 的三种分块、本地预分组 PyTorch 和两种 AllToAllV 专家流水线。数据不含编译、路由规划和捕图。

双批次 EP 另报七个 `WINDOW`。每个窗口用设备事件测量连续 30 次 Graph 回放的平均耗时，取八卡最大值。分别对同分块串行、双流、单独收发取窗口中位数。`HIDDEN` 估算值为（串行耗时 − 双流耗时）÷ 单独收发耗时。分母只包含取数与回传，分子包含事件开销和资源争用。对于 H ≥ 2048，`estimated_pct` 同时包含双流取数重叠及融合回写消除的时间。`return_saved_us` 是串行取数时独立回传与直接写回的时间差，`gather_hidden_pct` 是两边都直接写回时，双流相对串行节省的时间除以独立取数耗时。结果可能受抖动影响，不能直接当作硬件时间线上并发区间的占比。

### 八卡模型形状对照

[benchmark_models.py](benchmark_models.py) 使用模型公开配置的维度和固定种子的随机 BF16 输入。TP 表中的 K 是每卡输入维度。下投影取中间维度的 1/8，输出投影取所有头的值向量总宽度的 1/8。EP 表中的 E 为每卡路由专家数。每行从随机打分中选出互异的专家并使用归一化权重。基准不包含模型权重加载、路由计算、共享专家或完整推理。

| 模型配置 | TP 用例及每卡 M × N × K | EP 用例及每卡 token × H × I，E / TopK |
| --- | --- | --- |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json) | `4b-down` 128 × 2560 × 1216 | — |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) | `8b-o` 128 × 4096 × 512，`8b-down` 128 × 4096 × 1536，`8b-prefill` 512 × 4096 × 1536，`8b-2k` 2048 × 4096 × 1536 | — |
| [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B/raw/main/config.json) | `32b-down` 128 × 5120 × 3200，`32b-1k` 1024 × 5120 × 3200 | — |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json) | `30b-o` 128 × 2048 × 512 | `qwen` 256 × 2048 × 768，16 / 8 |
| [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/raw/main/config.json) | `lite-o` 128 × 2048 × 256 | `lite` 256 × 2048 × 1408，8 / 6 |
| 原有对照尺寸 | `control` 128 × 4096 × 256 | `control` 1024 × 512 × 512，4 / 2 |

```sh
torchrun --standalone --nproc-per-node=8 --numa-binding=exclusive \
  examples/ppu/fusion/distributed/benchmark_models.py --rounds 3 --samples 300
```

不指定用例时测整张表，也可传 `--tp 8b-o 8b-down --ep qwen`。传入 `--control /path/to/trusted/checkout` 时，脚本额外加载该目录下的原生 Python 模块并编译其中的 HGGC 源码。只使用可信、API 兼容的版本。两个版本共享当前运行时、编译器和输入。程序先校验 Eager，再对输入或分数取反和还原，逐次校验 Graph 回放。计时只覆盖 Graph。

TP 同时对照三种分块的 `gemm_allreduce` 和直接矩阵乘接原地 PCCL 的 `inplace`。`8b-2k` 和 `32b-1k` 还对照使用相同 [N,K] 权重的整批 `inplace_nk`。EP 对照 PyTorch AllToAllV、同分块串行 `serial`、新单批 `single` 和新双流 `native`。每个 `COST` 标识后续收发时间窗口所属的用例和版本。比较不同版本时，应同时看独立收发、同分块串行和端到端延迟，隐藏率相近时优先选择总延迟更低的路径。

仅交错测量目标路径与直接对照时，单独使用 `--paired`。`8b-down`、`32b-down` 和 `8b-prefill` 中，两边的矩阵乘共用同一份常驻 [K,N] 权重。EP 两边共用相同路由，单批也采用新版 tile 和实际网格大小。权重预排布与路由构建均不计时。

```sh
torchrun --standalone --nproc-per-node=8 --numa-binding=exclusive \
  examples/ppu/fusion/distributed/benchmark_models.py --paired --rounds 5 --samples 500 \
  --tp 8b-prefill 32b-1k 8b-2k --ep qwen lite control
```

在同机八张 ZW-M890P 上，加入旧版和分块对照，交错测量三轮，每条路径每轮 350 次。表中是各轮 Graph P50 / P95 的中位数，单位为微秒。512 行仍建议优先使用整批原地 PCCL。

| 用例 | 整批原地 PCCL | 相同权重布局的整批原地 PCCL | TileScale |
| --- | ---: | ---: | ---: |
| `8b-prefill` | 97.48 / 99.95 | 97.48 / 99.95 | 99.45 / 102.49 |
| `32b-1k` | 262.58 / 265.34 | 259.49 / 261.77 | 254.86 / 260.16 |
| `8b-2k` | 267.49 / 270.55 | 265.70 / 267.94 | 263.02 / 266.13 |

另做三次独立配对测试，每次五轮，每条路径每轮分别采样 500、500、1000 次。按 15 轮的中位数，`32b-1k` 的 P50 / P95 为 256.81 / 263.16 µs，整批原地 PCCL 为 263.23 / 266.66 µs。其 P95 有 12 轮更低。`8b-2k` 的两项耗时均在 15 轮中更低。`8b-prefill` 的 P95 在 15 轮中均较高。

相对 `64e5811d`，Qwen 和 DeepSeek 专家的 `estimated_pct` 分别从 34.46% 和 38.69% 变为 56.11% 和 56.89%。直接回写分别节省 24.88 和 15.23 µs。固定直接回写时，取数隐藏率分别为 62.67% 和 69.52%。

## 旧路径回归检查

在相同硬件、软件和绑核条件下，用原有 TP8 基准分别输出多轮 JSON。每次只比较一种算子。下面的例子比较三轮数据，分别取各形状、模式的 P50 和 P95 中位数。默认任一耗时上升即返回 1。可用 `--p50-limit 0.01 --p95-limit 0.05` 另行检查容差。采样配置或形状不一致时会报错。

```sh
python "$d/compare_tp8.py" --baseline b1-rs.json b2-rs.json b3-rs.json \
    --candidate c1-rs.json c2-rs.json c3-rs.json
```

## 计划与算子

| 接口 | 输入和输出 | 实现边界 |
|---|---|---|
| `projection.Projection(ctx, mode, M, N, K)` | BF16 输入和转置权重，详见下文 | 常驻 CTA 循环处理 64×128×32 分块，默认 78 个工作块，可传 `workers` |
| `low_precision.FP8AllGather(ctx, rows, weight, mx=True, chunks=2)` | 权重 [N,K]，输入 [rows,K]，输出 [P×rows,N] | 原生量化和 E4M3 GEMM。MX 按 32 通道传 E8M0，普通模式按行传 FP32。相邻块间重叠异步收集与矩阵乘 |
| `experts.GroupedGemm(ids, experts, N, K)` | 每行一个本地专家，权重 [E,N,K] | 一次提交多个专家，N 按 128 对齐，K 按 32 对齐 |
| `experts.RoutedExperts(ctx, ids, E, H, I, capacity=256)` | 输入 [T,H]，权重 [E,2I,H] 和 [E,H,I]，FP32 分数 [T,TopK] | H、I 按 128 对齐。FC1 读取来源卡并融合 SwiGLU，FC2 直接写回来源卡，按槽位 FP32 加权归约 |
| `sequence.flash_decode` | 所有 rank 共享查询，各自持有一个 KV 分片 | 每个查询只交换 FP32 分子、最大值和指数和。允许空 KV 分片 |
| `sequence.ring_attention` | 等长连续序列分片，可选因果掩码 | 异步环传 KV，每步原生在线 Softmax，无完整注意力矩阵 |
| `sequence.gated_delta` | BF16 的 Q、K、V，FP32 的 log_decay 和 beta | 每个 warp 维护一个状态列，按 rank 串行传递最终状态。适合显存受限场景 |

P 表示组大小。投影权重布局为 [N,K]。AG 模式 `ag` 通过单独的发布内核递增本卡代数，常驻 CTA 从已就绪的来源卡领取 Tile，按来源 rank 输出 [P×M,N]。模式 `ar` 按输出列将部分和写给归约卡，第二个内核归约并分发。模式 `qkv` 接收 [3N,K] 权重，输出 [3,P×M,N/P] 视图。模式 `o` 接收 [P×M,K/P] 输入并从各卡直接读取对应列。QKV 和 AR 每卡输出列数应按 128 对齐，O 每卡输入列数应按 32 对齐。

低精度计划同时量化输入和权重，数值参考需对两端采用同样缩放。每个分块收集后的行数应按 64 对齐，N 按 128 对齐，K 按 32 对齐。SP 输入为 [B,H,S,D] 连续 BF16，查询和键的 D 最大 128。GDN 的值宽度可独立指定。

## 同步和内存

映射计划要求 1–32 个 rank 在原始上下文与创建流上按相同次序调用。所有参与者都必须提交，包括没有 token 的 rank。使用同一套形状和参数，捕图前完成规划、编译、校准和预热。某个 rank 缺席时设备端等待不会自动恢复。归约、投影和本地 Grouped GEMM 的返回值可能复用缓冲区，需跨调用或跨上下文保留时先复制。

专家路由表在初始化时交换并排序。专家按 rank 连续均分，E 是本地专家数。允许重复路由和 -1 掩码。变化的分数直接传入，路由 ID 变化需要重建计划。每个分块复用固定的输入、激活与返回槽位，路由元数据和最终输出仍随总 token 数增长。
