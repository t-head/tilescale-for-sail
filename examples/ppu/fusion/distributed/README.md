# PPU 通信基建与通算融合

[动态 EP、TP MoE 和内核计时](inference.md) · [Qwen3 整模推理](qwen3_inference.py) · [跨机通信、变长 Attention 和流水线并行](run_cluster.py)

[构建和环境配置](../../../../docs/get_started/TileScale.md) · [算子源码](../../../../tilescale/ppu/kernels/) · [独立数值参考](../../../../tilescale/ppu/testing/cases.py)

在仓库根目录执行下面的命令。每个进程占用一张卡。PPU 运行使用 SAIL 版 PyTorch 和 PCCL，环境应支持所选通信操作和数据类型。CPU 模式使用 Gloo，能验证跨进程的切分、数值和路由。设备代码、显存映射、Graph 和实际通信带宽需要另行在 PPU 上验证。

[原生通算融合](native.md)介绍可选的常驻 CTA、分层归约、FP8、分块专家和序列并行实现，以及两卡至八卡的验证命令。

## 运行 16 项对照

```sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
d=examples/ppu/fusion/distributed
torchrun --standalone --nproc-per-node=2 "$d/run_fusion.py" --cpu
torchrun --standalone --nproc-per-node=8 "$d/run_fusion.py" --bf16 --stress --tokens 5 --chunks 3
torchrun --standalone --nproc-per-node=8 "$d/run_fusion.py" --bf16 --graph \
  --samples 100 --warmup 10 --rounds 5 --output baseline.json
```

| 选择参数 `--case` | 验证内容 | 实现 |
|---|---|---|
| `gemm_ar`, `gemm_ar_norm` | 分块投影与 AllReduce，后者接残差和 RMSNorm | [TP](../../../../tilescale/ppu/kernels/tp/projection.py) |
| `fp8_ag_gemm`, `mxfp8_ag_gemm` | 传输 E4M3 字节及行缩放或每 32 个通道的 E8M0 缩放，解量化后 GEMM | [TP](../../../../tilescale/ppu/kernels/tp/projection.py) |
| `ag_grouped_gemm` | 收集路由和输入时先计算本地专家 | [EP](../../../../tilescale/ppu/kernels/ep/grouped.py) |
| `dispatch_gemm_throughput`, `dispatch_gemm_latency` | 可变长度分发与专家投影 | [EP](../../../../tilescale/ppu/kernels/ep/grouped.py) |
| `gemm_combine_throughput`, `gemm_combine_latency` | 专家投影及 TopK 加权还原 | [EP](../../../../tilescale/ppu/kernels/ep/grouped.py) |
| `qkv_a2a`, `a2a_o_gemm` | Ulysses 序列分片和头分片的双向切换 | [SP](../../../../tilescale/ppu/kernels/sp/ulysses.py) |
| `ag_attention`, `ag_attention_causal` | 逐组收集 KV 并调用 SDPA，可用的 FlashAttention 后端由 PyTorch 选择 | [Attention](../../../../tilescale/ppu/kernels/sp/attention.py) |
| `ring_attention`, `ring_attention_causal` | 环形转发 KV，按块合并在线 Softmax | [Attention](../../../../tilescale/ppu/kernels/sp/attention.py) |
| `gdn` | 交换各段仿射变换，累计 Gated Delta 初态并校正本地输出 | [GDN](../../../../tilescale/ppu/kernels/sp/gdn.py) |

默认输入用于小规模正确性对照。新通用路径通过异步通信与多次计算提交实现流水线。原有 [MegaMoE](../megamoe/README.md) 和 TP8 专用路径仍可独立运行。SP 使用连续等长序列分片，QKV 头数必须能被组大小整除。GDN 以组内 rank 顺序连接序列。FP8 用例需要 PyTorch 支持 E4M3 转换。

`--case` 可以重复指定。`--stress` 让 EP 的 rank 0 不发送 token，其他 rank 的全部路由指向专家 0，包含重复专家和空接收分片。`--delay-ms 1` 在计时期间给 rank 0 人为加延迟。多机用同一脚本和相同参数，在各节点分别传入对应的 `--node-rank`，检查进程组范围和网络后端。示例如下。

```sh
torchrun --nnodes=2 --nproc-per-node=8 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" \
  "$d/run_fusion.py" --bf16 --stress --case dispatch_gemm_throughput --case ring_attention
```

## 通信、编译与调优

[DistributedContext](../../../../tilescale/ppu/runtime/context.py) 按组内 rank 组织地址。自动模式在同机使用 IPC，跨节点使用 Fabric，后者要求所有设备支持导出和映射 Fabric 句柄。可显式指定同机 `sailshmem`，每个进程只启用一个会话。拓扑探测的未知值表示运行时没有提供足够信息。传入 `require_atomics=True` 会拒绝无法确认原子能力的组合。

```python
from tilescale.ppu.runtime import DistributedContext

with DistributedContext(group=tp_group, backend="auto") as ctx:
    x = ctx.empty_symmetric((128, 256))
    flags = ctx.zeros_symmetric((2, ctx.world_size))
    scratch = ctx.workspace.reserve("projection", (4096,))
    launch(x.local, x.peer_ptrs, flags.local, flags.peer_ptrs, scratch.local)
```

所有成员以相同顺序申请、使用和释放缓冲区。所有分配、编译、调优和路由规划均在 Graph 捕获前进行。最后一次回放完成后才能退出上下文，退出后张量视图和指针表失效。旧导入路径继续指向新模块。

[通信 DSL](../../../../tilescale/ppu/language/) 的 `notify` 默认 release，`signal_add` 默认 acq_rel，`wait_eq/ge/gt/le/lt/ne` 默认 acquire，作用域均默认为 system。等待不隐含线程块同步。生产者应保证参与写入的线程在发布前完成协作，消费者应在访问前取得信号。对整数地址索引使用 `T.consume_token(index, token)`。调试时可传入 `T.wait(signal, epoch, max_spins=100000, rank=rank, slot=slot)`，超限打印状态并触发设备断点。默认关闭。

```sh
torchrun --standalone --nproc-per-node=8 "$d/benchmark_peer_allreduce.py" --backend ipc
```

这个实验性原生路径用 TileLang 将 BF16 GEMM 结果直接发布到对端双缓冲区，再按 tile 等待并归约。M、N、K 分别按 64、128、32 对齐。同一计划按同一流顺序调用，普通输出由下一次调用复用。脚本还比较 PCCL 分块执行、单独 GEMM 和通信，估算可隐藏的通信时间。估算值包含提交开销。

`tilelang.compile` 和 `@tilelang.jit` 接受 `compile_once=True, compile_group=group`。所有成员必须同时进入同一冷编译序列；同一节点应共享启用的磁盘缓存。每节点首个组成员先编译，其他进程再加载。可用 `tilescale.ppu.jit.precompile(build, configs, group)` 预热本地工厂，避免在已经启用编译协调的工厂外再套一层协调。

`@tilescale.autotune(configs, key, group=group)` 接受可重复执行的函数，按所有 rank 每轮最大耗时的 P50 选择配置。可选 `objective="max_rank_p95"`。惰性编译工厂须提供执行已编译算子的 `runner`。在 `key` 中列出影响选择且组内一致的参数，张量按形状、类型和步长编码。为闭包中未体现在源码的外部依赖更新 `version`。编译和调优缓存均遵循 `TILELANG_CACHE_DIR`。

## 通用专家接口

```python
from tilescale.ppu.collectives import dispatch_plan, dispatch, combine
from tilescale.ppu.kernels.ep.grouped import grouped_gemm

plan = dispatch_plan(topk_ids, num_experts, ep_group)
received, handle = dispatch(x, plan)
y = grouped_gemm(received, plan.expert_ids, weights, expert_rows=plan.expert_rows)
out = combine(y, handle, topk_weights)
```

专家按 rank 连续均分。权重形状为 `[local_experts, in, out]`。当 token 路由变化时重新建计划。收发可选 `precision="fp8"` 或 `"mxfp8"`。异步分发返回的第一个值及异步合并返回值都需要调用 `.wait()`。吞吐模式将本地专家和远端收发重叠，延迟模式减少分拆和重排，最优选择需要在目标机器上测量。

## 回归判定

在基线和候选环境分别使用相同的设备、SDK、形状、采样参数和运行方式。采样前预热。每轮交错测量 Eager 与 Graph，按最慢 rank 归并每次耗时，最后取多轮 P50、P95 各自的中位数。可重复传入 `--artifact` 指定要比较的生成源码和设备二进制文件，报告记录 SHA-256 变化。

```sh
torchrun --standalone --nproc-per-node=8 "$d/run_fusion.py" --bf16 --graph \
  --samples 100 --warmup 10 --rounds 5 --baseline baseline.json --output candidate.json \
  --p50-limit 0.03 --p95-limit 0.10
```

超过任一设定的相对涨幅则进程返回非零状态。阈值是可调整的筛查值。严格不允许延迟增加时将两项设为 0，并复测异常点。旧 TP8、MegaMoE 内核应另按原基准做前后版本对照。
