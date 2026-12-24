# PPU 通算融合案例

[动态 EP、TP MoE 和内核计时](distributed/inference.md) · [Qwen3 整模推理](distributed/qwen3_inference.py) · [跨机通信、变长 Attention 和流水线并行](distributed/run_cluster.py)

## 通信基建与通算流水线

[接口、16 项数值对照和性能回归命令](distributed/README.md) · [统一运行入口](distributed/run_fusion.py) · [PPU 对端写入 GEMM + AllReduce](distributed/benchmark_peer_allreduce.py)

## MegaMoE Prefill 与 Decode

[MegaMoE 支持场景与调用接口](megamoe/README.md) · [算子源码](../../../tilescale/ppu/megamoe/)

## 跨卡投影与归约

下表链接到各案例的运行脚本。卡数、依赖、启动参数和计时方式见 [PPU 运行指南](../../../docs/get_started/TileScale.md)。

| 算子 | 案例入口 |
| --- | --- |
| DeepSeek V4 查询投影 | [AllGather + GEMM 对照](distributed/benchmark_deepseek_v4_projection.py) · [TP8 归一化、通信与投影融合](distributed/benchmark_ppu_v4_q_projection.py) |
| GEMM + ReduceScatter | [行并行基准](distributed/benchmark_ppu_gemm_reduce_scatter.py) · [TP8 下投影](distributed/benchmark_tp8_gemm_reduce_scatter.py) · [接残差与 RMSNorm](distributed/benchmark_tp8_gemm_reduce_scatter_rmsnorm.py) |
| AllReduce + 残差 + RMSNorm | [TP8 解码基准](distributed/benchmark_tp8_allreduce_rmsnorm.py) |
| 对端访存与 GEMM | [双卡对端读与残差](distributed/example_ppu_peer_read_residual.py) · [跨进程 IPC 版本](distributed/example_ppu_ipc_peer_read_residual.py) · [双卡 AllGather + GEMM](distributed/example_ppu_allgather_gemm.py) · [sailSHMEM GEMM 基准](distributed/benchmark_ppu_sailshmem_gemm.py) |
