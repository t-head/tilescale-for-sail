"""EP64 W4A4 routed-expert parity and graph ABBA against RSInfer ppu/main."""

import argparse
import json
import os
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F

from kernels import ds1017_formats as formats, ppu_formats
from kernels.ppu.ep64_sail import eligible, select_regime
from kernels.ppu.ops import PPUKernels
from kernels.ppu.random_gate import random_gate
from kernels.ppu.triton_ops import fused_random_gate

from rsinfer import historical_layout
from tilescale.ppu.ep64.ep64_decode import H, I, R, TOPK
from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe

CAPACITY = 1536


def log(*a):
    if dist.get_rank() == 0:
        print(*a, flush=True)


def require_all(condition, message):
    ok = torch.tensor(int(condition), device="cuda", dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    if not ok.item():
        raise RuntimeError(message)


def projection(experts, n, k, device, gate):
    values, scales = [], []
    for expert in experts:
        gen = torch.Generator(device=device).manual_seed(11000 + 2 * expert + int(gate))
        x = torch.randn((n, k), generator=gen, device=device) * (k**-0.5)
        w, s = formats.quantize_fp4(x)
        values.append(w)
        scales.append(s)
    w, s = torch.stack(values), torch.stack(scales)
    if gate:
        w = ppu_formats.interleave_w13_rows(w)
        s = ppu_formats.interleave_w13_rows(s)
    slab = ppu_formats.pack_mxfp4_scales(s)
    expected = s.unflatten(-1, (-1, 2)).transpose(1, 2)
    require_all(torch.equal(slab, expected), "SDK scale layout differs from K32 pairs")
    return w, ppu_formats.mxfp4_scale_view(slab)


def capture(fn):
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    dist.barrier()
    with torch.cuda.graph(graph):
        fn()
    return graph


def measure(graph, iters):
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    end.synchronize()
    us = torch.tensor([start.elapsed_time(end) * 1000 / iters], device="cuda", dtype=torch.float64)
    all_us = torch.empty(R, device="cuda", dtype=torch.float64)
    dist.all_gather_into_tensor(all_us, us)
    return all_us.tolist()


def run_case(args, layer, backend, symm, pairs, group, t, shared, include_shared):
    rank = dist.get_rank()
    device = symm.buffer.device
    log("STEP", t, "Philox")
    scores, ids = fused_random_gate(t, 448, TOPK, rank, device)
    wc, ic = random_gate(t, 448, TOPK, rank, torch.device("cpu"), None)
    require_all(torch.equal(ids.cpu(), ic) and torch.allclose(scores.cpu(), wc), "Philox mismatch")
    gen = torch.Generator(device=device).manual_seed(20000 + rank + t // 4)
    x = torch.randn((t, H), generator=gen, dtype=torch.bfloat16, device=device)
    outputs = [torch.empty_like(x) for _ in range(2)]
    counts = [torch.zeros(7, dtype=torch.int32, device=device) for _ in range(2)]
    spec = select_regime(t)
    sail = backend._ep64_sail if spec is not None else None
    if spec is not None:
        require_all(
            sail is not None
            and eligible(t, R, 448, TOPK, H, I, CAPACITY)
            and sail.regime_for(t) == spec
            and sail.compatible(symm, pairs, counts[0])
            and backend._deep_gemm.get_num_sms() == 39,
            "Expected RSInfer SAIL path unavailable",
        )
    # No timing if the baseline silently falls back to another input path.
    require_all(backend._w4_input is not None, "RSInfer W4A4 input publisher unavailable")
    tag = dict(
        tokens=t,
        routing="physical_philox",
        activation_seed=20000 + t // 4,
        baseline=spec.name if spec else "sdk",
    )

    def routed():
        return backend._ep_mega_moe_chunk(symm, x, ids, scores, *pairs, 10.0, counts[0], outputs[0], sail)

    (up, su), (down, sd) = pairs
    p13 = su.transpose(1, 2).unsqueeze(-1).view(torch.uint8)
    p2 = sd.transpose(1, 2).unsqueeze(-1).view(torch.uint8)
    sw13, ss13, sw2, ss2 = shared
    chunk = backend._ep_mega_moe_chunk
    traces = []

    def record(*a, **kw):
        actual = a[-1]
        assert actual is sail
        traces.append(actual.regime_for(t).name if actual else "sdk")
        return chunk(*a, **kw)

    def full():
        outputs[0] = backend._moe_impl(
            group,
            x,
            None,
            None,
            None,
            up,
            p13,
            down,
            p2,
            sw13,
            ss13,
            None,
            sw2,
            ss2,
            None,
            TOPK,
            1.0,
            10.0,
            None,
            None,
            counts[0],
            None,
            allow_mega=True,
        )

    baseline = full if include_shared else routed
    tag["shared"] = include_shared

    def shared_fn(inp):
        return backend._shared_expert_bf16(inp, sw13, ss13, sw2, ss2, 10.0)

    def candidate():
        return layer.forward_routed(
            x,
            ids,
            scores,
            *pairs[0],
            *pairs[1],
            taken=counts[1],
            out=outputs[1],
            max_tokens_global=t,
            projection_schedule=args.projection_schedule,
            shared_fn=shared_fn if include_shared else None,
        )

    with (
        patch.object(backend, "_moe_gate", lambda *a, **kw: (scores, ids, True)),
        patch.object(backend, "_ep_mega_moe_chunk", record),
    ):
        # Check a partially masked token and an entirely masked one before the regular batch.
        clean = (ids.clone(), scores.clone())
        for masked in (True, False):
            if masked:
                ids[-1], scores[-1] = -1, 0
                ids[0, 1], scores[0, 1] = -1, 0
            else:
                ids.copy_(clean[0])
                scores.copy_(clean[1])
            hist = torch.bincount(ids[ids >= 0], minlength=448).int()
            dist.all_reduce(hist)
            expected = hist[7 * rank : 7 * rank + 7]
            for c in counts:
                c.zero_()
            baseline()
            candidate()
            ref, got = (o.float().flatten() for o in outputs)
            cosine = F.cosine_similarity(ref, got, dim=0)
            rel = (ref - got).norm() / ref.norm().clamp_min(1e-12)
            stats = torch.stack((-cosine, rel, (ref - got).abs().max()))
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
            require_all(all(torch.equal(c, expected) for c in counts), "Incorrect local expert counts")
            if rank == 0:
                print(
                    "METRIC",
                    json.dumps(
                        dict(
                            **tag,
                            masked=masked,
                            min_cos=-stats[0].item(),
                            max_rel_l2=stats[1].item(),
                            max_abs=stats[2].item(),
                        )
                    ),
                    flush=True,
                )
            if not torch.isfinite(stats).all() or -stats[0].item() < 0.9985:
                raise RuntimeError("W4A4 failed the EP64 cosine gate")
        eager = [o.clone() for o in outputs]
        graphs = [capture(fn) for fn in (baseline, candidate)]
    require_all(traces == [tag["baseline"]] * 3, "unexpected execution path")
    for c in counts:
        c.zero_()
    for o in outputs:
        o.fill_(float("nan"))
    for g in graphs:
        for _ in range(10):
            g.replay()
    require_all(
        all(torch.equal(a, b) for a, b in zip(eager, outputs)) and all(torch.equal(c, expected * 10) for c in counts),
        "Graph replay disagrees with eager or cumulative counts",
    )
    # Change captured inputs in place. Both the outputs and counters must follow
    # the new routing even after both symmetric window slots have been reused.
    ids.fill_(-1)
    scores.zero_()
    for c in counts:
        c.zero_()
    for g in graphs:
        g.replay()
    if include_shared:
        require_all(
            torch.equal(*outputs) and all(not c.count_nonzero().item() for c in counts),
            "Shared expert parity with empty routes",
        )
    else:
        require_all(
            all(not o.count_nonzero().item() for o in outputs + counts),
            "Stale rows or counts after an empty route",
        )
    ids.copy_(clean[0])
    scores.copy_(clean[1])
    for g in graphs:
        g.replay()
    require_all(
        all(torch.equal(a, b) for a, b in zip(eager, outputs)) and all(torch.equal(c, expected) for c in counts),
        "Failed to restore original routes",
    )
    if include_shared:
        log("PASS", t, spec.name if spec else "sdk")
    if include_shared:
        log("CHECK", t, "graph counts, mask and restore passed")
    samples = [[], []]
    for block in range(args.blocks if include_shared else 0):
        for pos, version in enumerate((0, 1, 1, 0)):
            per_rank = measure(graphs[version], args.iters)
            elapsed = max(per_rank)
            samples[version].append(elapsed)
            if rank == 0:
                print(
                    "RAW",
                    json.dumps(
                        dict(
                            **tag,
                            block=block,
                            pos=pos,
                            version=["rsinfer", "tilescale"][version],
                            iters=args.iters,
                            max_us=elapsed,
                            rank_us=per_rank,
                        )
                    ),
                    flush=True,
                )
    if args.blocks and include_shared:
        require_all(
            all(torch.equal(a, b) for a, b in zip(eager, outputs))
            and all(torch.equal(c, expected * (1 + args.blocks * 2 * (10 + args.iters))) for c in counts),
            "post-timing graph parity failure",
        )
    if rank == 0 and args.blocks and include_shared:
        a, b = map(median, samples)
        print(
            "MEDIANS",
            json.dumps(dict(**tag, rsinfer_us=a, tilescale_us=b, latency_reduction_pct=100 * (1 - b / a))),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512, 1024])
    parser.add_argument("--blocks", type=int, default=0, help="ABBA blocks per case, default checks only")
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--projection-schedule", choices=("serial", "split", "overlap", "fold"), default="serial")
    args = parser.parse_args()
    if min(args.tokens) < 2 or max(args.tokens) > CAPACITY or args.blocks < 0 or args.iters <= 0:
        parser.error("Expected T=2..1536, nonnegative blocks, positive iterations")
    if int(os.environ.get("WORLD_SIZE", 0)) != R:
        parser.error("Use 64 ranks in one idle IMEX domain")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device())
    pg = dist.group.WORLD
    group = SimpleNamespace(size=R, rank=rank, device_group=pg)
    log("READY", args)
    backend = PPUKernels(mega_moe_max_tokens=CAPACITY, mnnvl_sizes=(R,))
    if backend._w4_input is not None:
        publish = backend._w4_input.try_publish

        def publish_checked(*args):
            if not publish(*args):
                raise RuntimeError("RSInfer input publisher rejected the benchmark layout")
            return True

        backend._w4_input = SimpleNamespace(try_publish=publish_checked)
    layer = None
    try:
        order = historical_layout()
        experts = order[7 * rank : 7 * rank + 7]
        pairs = projection(experts, 2 * I, H, device, True), projection(experts, H, I, device, False)
        log("WEIGHTS")
        symm = backend._get_symm_buf(group, CAPACITY, 448, TOPK, H, I)
        config = MegaMoEConfig.rsinfer_ep64(CAPACITY, activation_bits=4)
        layer = create_megamoe(config, group=pg, device=device)
        torch.manual_seed(8172)
        shared = (
            *ppu_formats.quantize_fp8_128(torch.randn((2 * I, H), device=device) * (H**-0.5)),
            *ppu_formats.quantize_fp8_128(torch.randn((H, I), device=device) * (I**-0.5)),
        )
        assert backend._moe_path(H, I, group) == "mega_moe"
        log("FABRIC")
        for t in args.tokens:
            for inc in [False, True]:
                run_case(args, layer, backend, symm, pairs, group, t, shared, inc)
        dist.barrier()
        log("DONE")
    finally:
        if layer is not None:
            layer.close()
        backend.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
