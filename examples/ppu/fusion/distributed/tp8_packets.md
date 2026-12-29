# TP8 Graph benchmark for BF16 projections

This opt-in example runs on eight peer-accessible ZW-M890P devices. For short projections it keeps the AcBLAS GEMM identical on both paths. The alternative collective uses a TileScale Fabric window, with two BF16 values and an epoch in one system-scope atomic. The local rank bypasses the network. Ticket assignment ensures an earlier stripe cannot be blocked by a later, already resident stripe. The two slots alternate on each replay.

The protocol assumes a fixed shape and one ordered stream per rank. All eight ranks must submit the same sequence. Do not share a mailbox between concurrent graphs. Recreate the workspace before the 32-bit epoch wraps. A missing rank can stall the group. This is a microbenchmark, with no change to default dispatch.

## Reproduce

Build and install the PPU wheel from this revision. Use a compatible PPU SDK and put the selected AcBLAS, PCCL and NCCL wrapper directories first in LD_LIBRARY_PATH. Run from the repository root. The benchmark logs loaded library paths. The group backend must provide `_comm_ptr()`.

```bash
set -eu
d=examples/ppu/fusion/distributed
sdk=${PPU_SDK:-/usr/local/PPU_SDK}
build=$(mktemp -d)
cat tilescale/ppu/kernels/native/stream.hg "$d/packet.hg" > "$build/packet.hg"
"$sdk/bin/hgcc" -x hg -arch=ppu_15 -shared -Xcompiler=-fPIC -std=c++17 -O3 \
  -I tilescale/ppu/include -L"$sdk/lib" -lhggc "$build/packet.hg" -o "$build/pkt.so"
export TILESCALE_PACKET_LIB="$build/pkt.so"
for mode in profile formal extra large; do
  MODE="$mode" timeout 600 torchrun --standalone --nproc-per-node=8 "$d/bench_p0.py"
done
```

## Reading the output

- AG gathers M rows per rank, then projects 4096 to 1536. AR and RN project 1536 to 4096 before summing all partials. RN adds a local residual and RMSNorm and checks both outputs. RS projects M global rows from 1536 to 4096 and returns M/8 rows per rank.
- P uses out-of-place PCCL. I uses in-place AllReduce. For RN the number after P or I is the standalone normalization thread count. T uses the packet kernel for short AG, AR and RS. AR at M=8 and 16 uses a two-phase protocol in one kernel. Each rank reduces its own eighth of the vector and broadcasts the result into a separate mailbox. This cuts remote payload by 75% versus one-shot AR, including the epoch tags. Smaller cases keep one-shot AR. RN uses TileScale's existing AllReduceResidualRMSNorm after AcBLAS. All buffers and weights are prepared before capture.
- Formal tests change inputs three times after capture and require a maximum rank-relative L2 error below 0.02 against the PCCL path. This is a cross-implementation agreement check. Each RES row reports slowest-rank P50/P95 in microseconds. Compare the median of five rounds of 400 interleaved samples after 15 warmups per path. Extra expands RN to ten controls. Profile measures each stage as a separate graph over three rounds of 200 samples. Independent replay costs are not additive.
- The extra epoch doubles the transmitted bytes per BF16 pair. A single launch can help short exchanges, while sustained bandwidth limits the useful range. Check the target shape before adopting this path.

## Large ReduceScatter

MODE=large covers 512, 1024, 2048 and 4096 global rows. Use the TileScale Python sources from this PR for the optional projection and reduction parameters. The reference uses the full AcBLAS projection and a direct PCCL ReduceScatter. The candidate uses TileScale's BF16 projection, writing partials straight to a double-buffered peer mailbox. Smaller projections rotate the owner across column groups. At the stream boundary a single CTA per rank publishes completion to each peer and waits on local flags. The reduction reads local tiles after the rendezvous. Keep the flag buffer private to the plan and zero it before the first invocation.

Generation g can start reading only after all ranks have published g. A sender therefore finishes reading g before it can publish g+1. No sender can start overwriting the same slot at g+2 until all peers have published g+1. Sequence numbers are monotonic and a later publication covers all earlier stores. These assumptions require ordered streams and all ranks participating. An absent peer may stall the graph.

The benchmark calls private TileScale compilation helpers to isolate schedule choices. The default GemmReduceScatter plan does not select this example automatically.
