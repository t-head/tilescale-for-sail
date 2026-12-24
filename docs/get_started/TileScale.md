# TileScale on SAIL PPU

Build the [PPU wheel](../../README.md#installation) with PyTorch for SAIL and the SDK active. One distribution installs both `tilelang` and `tilescale`. Use a clean environment to avoid mixing files from a standalone TileScale installation.

```sh
source /usr/local/PPU_SDK/envsetup.sh
python -m pip install -v .
python -m pytest -q testing/python/ppu/tilescale \
  testing/python/ppu/language/test_ppu_system_atomic.py \
  testing/python/ppu/language/test_ppu_language_dialect.py
```

Run the commands below from the checkout root with the corresponding PPUs visible. Use the same SDK throughout compilation and execution. The [MegaMoE guide](../../examples/ppu/fusion/megamoe/README.md) covers EP8, EP16 and EP64 separately.

## Distributed fusion APIs and regression cases

See the [fusion guide](../../examples/ppu/fusion/distributed/README.md) for the distributed context, signal protocol, coordinated compilation, group tuning and the TP, EP and SP test matrix. The new portable examples support Gloo CPU checks. Peer memory, the native publication kernel and graph replay require the PPU environment.

## Peer access on two devices

```sh
d=examples/ppu/fusion/distributed
python "$d/example_ppu_peer_read_residual.py" --owner 0 --reader 1
python "$d/example_ppu_ipc_peer_read_residual.py" --rounds 16
python "$d/example_ppu_allgather_gemm.py"
torchrun --standalone --nproc-per-node=2 "$d/benchmark_ppu_gemm_reduce_scatter.py" \
  --rows 128 512 2048 --hidden 512 --width 4096 --chunks 2 --samples 80
```

Use `from tilescale.ppu import language as T` for rank-indexed copies. Pass a one-dimensional table of mapped device addresses in `peer_pointers` and exactly one of `src_pe` or `dst_pe`. All ranks use the same layout. Keep allocations and mappings live until readers finish. Order payload writes before signaling readiness and wait for acknowledgement before reusing a slot. A system fence orders the calling thread's accesses and does not synchronize all ranks.

## Tensor parallelism on eight devices

The following synthetic cases use eight peer-accessible M890P devices on one host. Set `NVSHMEM_DIR` to the SAIL installation containing `lib/libnvshmem_host.so`. All workers must allocate symmetric buffers in the same order and enter the same collectives. Each rank owns a device. Initialize its process group before opening a `SailShmem` session.

```sh
export LD_LIBRARY_PATH="$NVSHMEM_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NVSHMEM_SYMMETRIC_SIZE=256M NVSHMEM_REMOTE_TRANSPORT=none NVSHMEM_DISABLE_IBGDA=1
d=examples/ppu/fusion/distributed
torchrun --standalone --nproc-per-node=8 "$d/benchmark_tp8_allreduce_rmsnorm.py" \
  --tokens 1 4 16 32 --norm-threads 256 --warmup 25 --samples 300 --output norm.json
torchrun --standalone --nproc-per-node=8 "$d/benchmark_tp8_gemm_reduce_scatter.py" \
  --tokens 512 1024 4096 --chunks 2 --graph --warmup 25 --samples 200 --output rs.json
torchrun --standalone --nproc-per-node=8 "$d/benchmark_tp8_gemm_reduce_scatter_rmsnorm.py" \
  --tokens 512 1024 4096 --chunks 2 --check-only
torchrun --standalone --nproc-per-node=8 "$d/benchmark_ppu_v4_q_projection.py" \
  --rows 64 --first-ranks 8 --transports dma tilelang --output projection.json
```

The down projection uses BF16 inputs with a local K of 1536 and an output width of 4096. A rank receives one eighth of the global rows. The reference computes local GEMMs in FP32, rounds the partials to BF16 and reduces them in FP32. The PCCL control may round after each addition, so its error is scaled by the sum of the absolute partials. The fused path is checked directly against the rounded reference. Both tests change inputs during graph replay and delay one producer to exercise slot reuse.

## Comparing builds

Keep the script, device placement, seeds, SDK, input shapes and sample counts fixed. Isolate the two builds and their JIT caches. Run from outside either source tree to ensure that each process imports the intended wheel. Check `tilelang.__file__` and `tilescale.__file__` first.

Alternate the builds on idle hardware and retain each report. Compare the median of the per-run P50 and P95 for each shape and mode separately. TP8 timings include host submission and stream completion on the slowest rank per iteration. MegaMoE reports the maximum rank mean from device events over a graph replay loop. Exclude initialization and compilation from both measurements.

For outliers, repeat with `--trace-rank-entry` to identify late workers. The down projection also accepts `--trace-stages` and `--trace-publication` with `--graph`. Collect traces separately from the latency comparison.
