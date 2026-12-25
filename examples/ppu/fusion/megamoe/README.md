# PPU MegaMoE 支持场景

[统一入口](../../../../tilescale/ppu/megamoe/__init__.py) · [配置与调度约束](../../../../tilescale/ppu/megamoe/config.py) · [权重打包与前向调用](../../../../tilescale/ppu/megamoe/api.py)

H 和 I 分别为路由专家的隐藏维度和中间维度，E 为全组专家槽数。容量是所有 rank 共同约定的每卡 token 上界。

| 场景 | EP | H / I | E / TopK | 每卡容量 | 配置 |
|---|---:|---:|---:|---|---|
| ATREX Decode 整层 | 8、16 | 4096 / 1024 | 512 / 10 | 固定 4 | `MegaMoEConfig.atrex(ep_size)` |
| Qwen4.5 W4A4 Decode | 16 | 2560 / 2560 | 640 / 10 | 1–512 | `MegaMoEConfig.qwen45(capacity)` |
| Qwen4.5 W4A4 Decode（实验） | 32 | 2560 / 2560 | 640 逻辑、768 物理 / 10 | 1–512 | `MegaMoEConfig.qwen45(capacity, ep_size=32)` |
| RSInfer W4A4 Decode | 8 | 5120 / 2304 | 416 / 6 | 1–4096，4、64、256 有专用调度 | `MegaMoEConfig.rsinfer(capacity)` |
| RSInfer W4A4 Prefill | 8 | 5120 / 2304 | 416 / 6 | 向上选 140、280、1120、4096、8192、32768 | `MegaMoEConfig.rsinfer_prefill(max_tokens)`，建计划时指定 `profile="prefill"` |
| RSInfer E448 W4A8 Decode | 64 | 5120 / 2304 | 448 / 6 | 16–512，`philox=True` 时 16–1280 | `MegaMoEConfig.rsinfer_ep64(capacity)` |
| RSInfer E448 W4A4 Decode（实验） | 64 | 5120 / 2304 | 448 / 6 | 16–1536 | `MegaMoEConfig.rsinfer_ep64(capacity, activation_bits=4)` |
| 通用 MXFP4 SwiGLU 路由专家 | 1–16 | H 按 128 对齐，I 按 64 对齐 | E 均分，每卡 ≤256，TopK ≤32 且 ≤E | 1–4096，受显存和 32 位索引约束 | `MegaMoEConfig(ep_size, H, I, E, top_k, capacity)` |

## 路由专家接口

```python
from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe, mega_moe, pack_experts

cfg = MegaMoEConfig.qwen45(512)
l1, l2 = pack_experts(cfg, fc1, fc2, group=group)
plan = create_megamoe(cfg, group=group)
try:
    mega_moe(out, l1, l2, plan, x=x, topk_idx=ids, topk_weights=scores)
finally:
    plan.close()
```

- 每层加载时打包一次。原始 FC1 和 FC2 各为 E2M1 字节 `[E_local,N,K/2]` 与 uint8 UE8M0 缩放 `[E_local,N,K/32]`。FC1 的 N=2I、K=H，先放全部 gate 行再放 up 行。FC2 的 N=H、K=I。已有对应内核的打包权重可直接传入。
- 输入和输出为连续 BF16 `[T,H]`，路由 ID 和分数分别为连续 int64（EP32 用 int32）和 FP32 `[T,TopK]`。每行有效 ID 互异，-1 表示屏蔽。可选 `taken` 为累加用的 int32 `[E_local]`。所有 rank 按相同顺序调用，空 rank 也要参加。捕图前预热，销毁图后再释放计划。
- [Qwen4.5 EP16](../../../../tilescale/ppu/ep16/qwen45/) 要求同一 Fabric 域、SiTU 4/25、每卡初始连续持有 40 个专家。打包时在 EP 组内重排，输入保持逻辑 ID，槽 i 对应专家 `16*i + ep_rank`。可同时传入 `shared_input`、`shared_output` 和 `shared_weights=(shared_fc1, shared_fc2)` 并行执行独立 FP8 共享专家。共享输入输出为 BF16 `[T,5120]`，中间维度 1280，权重使用 E4M3FN 和 128×128 分块 FP32 缩放。
- [Qwen4.5 EP32](../../../../tilescale/ppu/megamoe/ep32.py) 要求 32 卡同一 Fabric 域。每卡从连续的 20 个专家开始，打包后有 24 个物理槽位，`taken` 按物理槽位累加。支持与 EP16 相同的独立 FP8 共享专家。路由分数按 BF16 舍入。使用 `run.py --case qwen45-ep32 --tokens 160 --shared --iters 10` 在 32 个进程中验证，可加 `--ragged` 覆盖空卡。
- EP32 默认交错放置。也可给 `pack_experts` 传入逐层的 `placement`，每个 rank 提供相同的 768 项整数序列。第 `32*i+r` 项是 rank r 的第 i 个槽位对应的逻辑 ID。每个逻辑 ID 至少出现一次，重复表示副本，-1 表示空槽。按源 rank 轮转选择副本，查找表随 FC1 打包，分发时直接映射逻辑 ID。所有层可复用同一计划。
- EP32 前向可传连续 bool `padding[T]`，True 屏蔽该行路由。传入 `quantized=(q, scales)` 可在加权合并时额外写出连续 E4M3FN `[T,2560]` 及 FP32 `[20,T]`，每 128 列一个缩放值。共享分支独立输出。
- 其余路由专家使用物理 ID。[EP8 Prefill](../../../../tilescale/ppu/megamoe/prefill/) 要求同机 8 张 39 SM PPU、兼容的 SAIL 与 DeepGEMM，支持借用对称工作区。[EP64](../../../../tilescale/ppu/ep64/) 要求同一 Fabric 域，每卡 7 个物理专家。各卡行数不同时传入相同的 `max_tokens_global`。

## 含 router 的整层接口

- [ATREX EP8](../../../../tilescale/ppu/kernels/ep/ep8_megamoe.py) 使用同机八卡。创建计划时传入 `weights`、`session` 和 `stack`，前向调用 `plan(x)`。调用方管理 SailShmem 会话和 ExitStack。
- [ATREX EP16](../../../../tilescale/ppu/ep16/) 使用双机各八卡和 Fabric 窗口。默认 `general`，均衡路由可选 `balanced`。前向传入输入、router 权重、路由专家权重与缩放、偏置和共享专家权重。输出缓冲在下一次调用时复用。

### EP32 固定 160 行解码

所有 rank 都有 160 行时，可用 `MegaMoEConfig.qwen45(160, ep_size=32, row12s=True)` 创建配置。用同一配置调用 `pack_experts` 和 `create_megamoe`，然后按原来的 `mega_moe` 接口传入逻辑 Top-K 编号和权重。模型侧的门控和 Top-K 计算由调用方负责。默认配置不变，变长和空卡请继续使用默认计划。

每个 token 的有效专家 ID 必须互异。每个源 rank 发给同一物理专家的计数最多为 160，能用一个字节表示。派发前在量化输入时一次性生成物理路由，32 个发送块发布带轮次标记的双缓冲计数，12 个 warp 各读取两个专家的计数。屏蔽位置用 `-1`，也支持整行 `padding`。

权重打包时按投影检查 UE8M0 字节跨度。跨度不超过 15 时用四位偏移无损编码，并校验还原值。FC1 超出范围时只压缩 FC2，FC2 超出范围时两者均保留原尺度。图捕获前用实际打包结果预热每种布局。不要跨配置复用打包权重或在同一个通信组中混用不同的调度。

## 如何选择调度

优先使用 `profile="auto"`，在构图前按全组上界选定计划。输入分布、硬件和共享分支会影响实际耗时。不同精度的计划需要分别检查数值结果。

| 场景 | 自动路径或推荐入口 | 对照方式 |
|---|---|---|
| EP8 E416 Decode | 4 行用 tiny，16 和 32 行用 M32，64 行用 affinity，256 行用 swap128 | 同一容量对比 `--profile m16` 和 `--profile m32`。256 行还可试 `pair8`。仅同机且符合约束时才可显式使用 DMA。 |
| EP8 Prefill | 用 `rsinfer_prefill` 和 `profile="prefill"`，小桶、打包和跨块内核按全组上界选择 | 用 `--case ep8-prefill` 覆盖六个桶，小桶请勿省略 prefill 选择。 |
| EP16 Qwen4.5 | 根据当前设备任务数缩短 Gather、FC1、FC2 之间的距离 | 用 `--shared` 与 `--ragged` 分别测共享分支和不等长输入。 |
| EP32 Qwen4.5 | 变长用默认计划，固定 160 行可选 `row12s` | 传入相同的路由与权重分别运行默认配置和 `--row12s`。 |
| EP64 W4A8 | 默认按负载选取策略，Philox 用 `--philox` | 对照时保持相同的全组上界，不能用单卡实际行数决定跨卡调度。 |
| EP64 W4A4 | 默认 serial，512 和 1024 行在满足布局时可用寄存器 FC1 | 从 512 行起可以用 `--projection-schedule split`、`overlap` 或 `fold` 对照。 |

### EP8 Prefill 的 SDK 兼容模式

默认大容量调度需要与打包内核匹配的 DeepGEMM 头文件。若头文件已更新，可以显式传入 `profile="prefill_compat"`，让 FC1 和 FC2 都使用原始 SDK 布局。它保留原有容量分桶和工作区校验，不启用 4096 行及以上的私有打包或跨块优化。

使用带 CUDA 接口的 SAIL DeepGEMM 时，可将 `DG_JIT_HGCC_COMPILER` 指向 SAIL SDK 自带的 `CUDA_SDK/bin/nvcc`。这是 SAIL 的兼容驱动，仍需 PPU SDK。请避免在编译环境中混入其他工具链的 C/C++ 头文件搜索路径。原生 HGGC 用户不需要设置这个变量。

## 运行用例

在安装了对应版本的环境中运行。多机命令每台执行一次，`NODE_RANK` 从 0 开始。各机使用同一组 rendezvous 地址和端口。尚无设备时可在任意用例后加 `--dry-run`，改用普通 Python 查看选桶和调度。

```bash
demo=examples/ppu/fusion/megamoe/run.py
python "$demo" --case ep64-w4a8 --tokens 32 64 128 256 512 1024 --philox --dry-run
torchrun --standalone --nproc-per-node=8 "$demo" --case ep8-decode --tokens 4 64 256 --iters 100
torchrun --standalone --nproc-per-node=8 "$demo" --case ep8-prefill --tokens 140 280 1120 4096 8192 32768

run_multi() {
  local nodes="$1"
  shift
  torchrun --nnodes="$nodes" --node-rank="$NODE_RANK" --nproc-per-node=8 \
    --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" "$demo" "$@"
}
run_multi 2 --case qwen45 --capacity 512 --tokens 0 1 32 160 256 512 --iters 100
run_multi 2 --case qwen45 --capacity 512 --tokens 1 160 512 --shared --ragged --iters 100
run_multi 4 --case qwen45-ep32 --tokens 160 --shared --row12s --iters 100
run_multi 1 --case ep8-decode --tokens 16 32 --routing skew --iters 100 --repeat 5
run_multi 1 --case ep8-prefill --profile prefill_compat --tokens 140 280 1120 4096 8192 32768 --iters 5
run_multi 2 --case qwen45 --capacity 512 --tokens 4 32 160 --routing random --shared --ragged --iters 100
run_multi 2 --case custom --shape 16 1024 512 64 4 --capacity 64 --tokens 1 16 64 --ragged
run_multi 8 --case ep64-w4a4 --tokens 16 32 64 128 256 512 1024
run_multi 8 --case ep64-w4a4 --tokens 512 1024 --projection-schedule overlap --iters 100 --repeat 5
run_multi 8 --case ep64-w4a8 --tokens 32 64 128 256 512 1024 --philox
```

`--shape` 依次为 EP、H、I、专家总数、TopK。默认按每档上界选择计划，`--capacity` 让整轮复用同一计划。每档检查有效路由、全屏蔽、恢复后的专家计数与输出有限性。指定 `--iters` 后额外检查图重放，预热 10 次，再报告最慢 rank 的每次平均耗时（µs）。合成路由由随机排列生成，`--philox` 只选择调度策略。该示例用于接入检查，模型精度和对照性能见各自专项用例。

`--routing uniform` 使用循环分配的专家编号，`random` 从随机分数中选择 Top-K，`skew` 对前 3 × Top-K 个专家增加偏置。三种输入均保证每行有效专家互异。`--repeat` 指定计时窗口数，报告各窗口最慢 rank 均时的中位数。EP64 的 `--dry-run` 还会显示当前上界对应的默认策略，方便在无设备时检查分块与调度边界。

## 专项对照

[独立示例](run.py) 使用合成输入。以下脚本对接外部参考实现，按需准备对应的运行环境。

- [EP8 整层](ep8/benchmark_ep8_megamoe_dsl.py) 和 [EP16 适配器](ep16/kernel.py) 对接 ATREX。
- [EP8 Decode](ep8/rsinfer.py) 从 `RSI_EP8_BUNDLE/bench` 加载对照脚本。[EP8 Prefill](ep8/prefill.py) 通过 `RSINFER_ROOT` 定位测试驱动，使用适配 SAIL 的 DeepGEMM 1.1.0。
- [EP64 W4A8](ep64/rsinfer.py)、[Philox 路由](ep64/philox_w4a8.py) 和 [W4A4](ep64/rsinfer_w4a4.py) 需要将 RSInfer 的 `engine` 目录加入 `PYTHONPATH`。
