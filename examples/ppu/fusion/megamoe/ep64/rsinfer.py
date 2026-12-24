"""EP64 E448 Decode. Run with torchrun on all eight hosts in an IMEX domain."""

import argparse
import os

import deep_gemm as dg
import torch
import torch.distributed as dist
import torch.nn.functional as F
from kernels import ppu_formats

from tilescale.ppu.ep64 import balanced_order, e448_policy
from tilescale.ppu.ep64.ep64_decode import H, I, R, TWO_I
from tilescale.ppu.ep64.weights import (
    W4A8_V5_INV_SCALE,
    pack_mxfp4_v5_to_store_shapes,
    view_v5_from_store_shapes,
)
from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe

BF16 = torch.bfloat16


def quantize_mxfp4_ref(w_f32):
    from kernels import ds1017_formats as formats

    e, n, k = w_f32.shape
    w_q, s_u8 = formats.quantize_fp4(w_f32.reshape(e * n, k))
    return w_q.reshape(e, n, k // 2).contiguous(), s_u8.reshape(e, n, k // 32).contiguous()


def dequant_w4a8_ref(w_u8, s_u8):
    from kernels import ds1017_formats as formats

    e, n, k2 = w_u8.shape
    return formats.dequant_fp4(w_u8.reshape(e * n, k2), s_u8.reshape(e * n, (k2 * 2) // 32)).reshape(e, n, k2 * 2)


def make_routing(t, e_total, topk, rank, device, skew=False, seed=2026):
    if t == 0:
        return (
            torch.empty((0, topk), dtype=torch.int64, device=device),
            torch.empty((0, topk), dtype=torch.float32, device=device),
        )
    if not skew:
        tok = torch.arange(t, device=device, dtype=torch.int64)
        kk = torch.arange(topk, device=device, dtype=torch.int64)
        step = max(1, e_total // topk)
        idx = (tok[:, None] * 17 + rank * 47 + kk[None, :] * step) % e_total
        w = torch.full((t, topk), 2.5 / topk, dtype=torch.float32, device=device)
        return idx.contiguous(), w.contiguous()
    g = torch.Generator(device="cpu").manual_seed(seed + rank * 37 + t)
    e_loc = max(1, e_total // R)
    probs_loc = torch.arange(1, e_loc + 1, dtype=torch.float32).pow(-0.65)
    probs = probs_loc.repeat(R + 1)[:e_total]
    probs = probs / probs.sum()
    idx = torch.multinomial(probs, t * topk, replacement=True, generator=g).view(t, topk).to(device)
    for k in range(1, topk):
        dup = (idx[:, :k] == idx[:, k : k + 1]).any(dim=1)
        idx[:, k] = torch.where(dup, (idx[:, k] + k * 7) % e_total, idx[:, k])
    w = torch.softmax(torch.randn((t, topk), generator=g), dim=-1).to(device=device, dtype=torch.float32) * 2.5
    return idx.contiguous(), w.contiguous()


def ref_routed_moe(x_all, idx_all, w_all, w13_f, w2_f, rank, e_lo, e_local, limit=10.0):
    ep = len(x_all)
    out_all = [torch.zeros((x_r.shape[0], H), dtype=torch.float32, device=x_r.device) for x_r in x_all]
    for sr in range(ep):
        if x_all[sr].shape[0] == 0:
            continue
        xr, ir, wr = x_all[sr].float(), idx_all[sr], w_all[sr]
        for el in range(e_local):
            mask = ir == (e_lo + el)
            if not mask.any():
                continue
            tok_i, k_i = mask.nonzero(as_tuple=True)
            g13 = F.linear(xr[tok_i], w13_f[el])
            mid = F.silu(g13[:, 0::2].clamp(max=limit)) * g13[:, 1::2].clamp(-limit, limit)
            out_all[sr].index_add_(0, tok_i, F.linear(mid, w2_f[el]) * wr[tok_i, k_i].unsqueeze(-1))
    for sr in range(ep):
        dist.all_reduce(out_all[sr], op=dist.ReduceOp.SUM)
    return out_all[rank]


def bench_graph_us(fn, warmup=24, iters=150, group=None):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    for _ in range(24):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    us = s.elapsed_time(e) * 1000.0 / iters
    t_us = torch.tensor([us], dtype=torch.float64, device="cuda")
    dist.all_reduce(t_us, op=dist.ReduceOp.MAX, group=group)
    del g
    return float(t_us.item())


def verify_default(moe, x, idx, w, b1, ws1, b2, ws2, w13_dq, w2_dq, rank, e_lo, e_local, tag, policy):
    inv = W4A8_V5_INV_SCALE
    device = x.device
    t_acc = int(x.shape[0])
    t_all = [None] * R
    dist.all_gather_object(t_all, t_acc)
    t_max_g = max(t_all)
    out = torch.empty((t_acc, H), dtype=BF16, device=device)
    taken = torch.zeros(e_local, dtype=torch.int32, device=device)
    moe.forward_routed(x, idx, w, b1, ws1, inv, b2, ws2, inv, out=out, taken=taken, max_tokens_global=t_max_g, policy=policy)
    torch.cuda.synchronize()

    x_all = [torch.empty_like(x) for _ in range(R)]
    idx_all = [torch.empty_like(idx) for _ in range(R)]
    w_all = [torch.empty_like(w) for _ in range(R)]
    dist.all_gather(x_all, x)
    dist.all_gather(idx_all, idx)
    dist.all_gather(w_all, w)

    ref = ref_routed_moe(x_all, idx_all, w_all, w13_dq, w2_dq, rank, e_lo, e_local)
    cos = F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item() if t_acc > 0 else 1.0
    rel = (out.float() - ref.float()).norm().item() / (ref.float().norm().item() + 1e-8) if t_acc > 0 else 0.0
    all_idx = torch.cat([ia for ia in idx_all if ia.shape[0] > 0], dim=0)
    exp_tk = torch.tensor([(all_idx == (e_lo + el)).sum().item() for el in range(e_local)], dtype=torch.int32, device=device)
    tk_diff = int((taken - exp_tk).abs().max().item())

    out_g = torch.empty((t_acc, H), dtype=BF16, device=device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        moe.forward_routed(x, idx, w, b1, ws1, inv, b2, ws2, inv, out=out_g, max_tokens_global=t_max_g, policy=policy)
    for _ in range(10):
        g.replay()
    torch.cuda.synchronize()
    g_diff = (out_g.float() - out.float()).abs().max().item() if t_acc > 0 else 0.0
    del g

    c_min = torch.tensor([cos], dtype=torch.float64, device=device)
    tk_max = torch.tensor([tk_diff], dtype=torch.int64, device=device)
    g_max = torch.tensor([g_diff], dtype=torch.float64, device=device)
    dist.all_reduce(c_min, op=dist.ReduceOp.MIN)
    dist.all_reduce(tk_max, op=dist.ReduceOp.MAX)
    dist.all_reduce(g_max, op=dist.ReduceOp.MAX)
    assert c_min.item() >= 0.9985, f"{tag} cos={c_min.item():.6f} < 0.9985"
    assert tk_max.item() == 0, f"{tag} tk_diff={tk_max.item()}"
    assert g_max.item() == 0.0, f"{tag} g10_diff={g_max.item()}"
    if rank == 0:
        print(f"  [PASS] {tag:28s} | min_cos={c_min.item():.6f} relL2={rel:.4f} tk_diff=0 g10_diff=0.00000", flush=True)


def pack_weights(e_local, device):
    w13_f = torch.randn((e_local, TWO_I, H), dtype=torch.float32, device=device) * (H**-0.5)
    w2_f = torch.randn((e_local, H, I), dtype=torch.float32, device=device) * (I**-0.5)
    w13_u8, s13_u8 = quantize_mxfp4_ref(w13_f)
    w2_u8, s2_u8 = quantize_mxfp4_ref(w2_f)
    w13_dq = dequant_w4a8_ref(w13_u8, s13_u8)
    w2_dq = dequant_w4a8_ref(w2_u8, s2_u8)
    w13_st, p13_st = pack_mxfp4_v5_to_store_shapes(w13_u8, s13_u8)
    w2_st, p2_st = pack_mxfp4_v5_to_store_shapes(w2_u8, s2_u8)
    b1, ws1 = view_v5_from_store_shapes(w13_st, p13_st, TWO_I, H)
    b2, ws2 = view_v5_from_store_shapes(w2_st, p2_st, H, I)
    return b1, ws1, b2, ws2, w13_dq, w2_dq


def historical_layout():
    """Build the placement from a separate calibration batch before timing."""
    counts = torch.zeros(384, dtype=torch.long)
    for rank in range(R):
        ids, _ = make_routing(512, 384, 6, rank, "cpu", skew=True, seed=9026)
        counts += torch.bincount(ids.flatten(), minlength=384)
    return balanced_order(counts.tolist())


def physical_ids(logical, order):
    slots = [[] for _ in range(384)]
    for physical, expert in enumerate(order):
        slots[expert].append(physical)
    lut = torch.tensor([[s[0], s[-1]] for s in slots], device=logical.device, dtype=torch.long)
    replica = torch.arange(logical.shape[0], device=logical.device)[:, None] % 2
    return lut[logical, replica].contiguous()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=512, choices=(8, 16, 32, 64, 128, 256, 512))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skew", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    device = torch.device(f"cuda:{local_rank}")
    pg = dist.group.WORLD
    torch.manual_seed(777 + rank)

    from kernels.ppu import triton_ops as _triton_ops

    sw13_u8, ss13_f32 = ppu_formats.quantize_fp8_128(torch.randn((TWO_I, H), device=device) * (H**-0.5))
    sw2_u8, ss2_f32 = ppu_formats.quantize_fp8_128(torch.randn((H, I), device=device) * (I**-0.5))

    def shared_fp8_fn(xc):
        xq, xsf = _triton_ops.bf16_to_fp8_1x128(xc)
        gu = torch.empty((xc.shape[0], TWO_I), dtype=BF16, device=xc.device)
        dg.fp8_gemm_nt((xq, xsf), (sw13_u8.view(torch.float8_e4m3fn), ss13_f32), gu)
        hq, hsf = _triton_ops.silu_mul_to_fp8_1x128(gu, 10.0)
        y_sh = torch.empty((xc.shape[0], H), dtype=BF16, device=xc.device)
        dg.fp8_gemm_nt((hq, hsf), (sw2_u8.view(torch.float8_e4m3fn), ss2_f32), y_sh)
        return y_sh

    t = args.tokens
    inv = W4A8_V5_INV_SCALE
    moe = create_megamoe(MegaMoEConfig.rsinfer_ep64(), group=pg, device=device)
    try:
        order = historical_layout()
        chunks = []
        for expert in order[rank * 7 : (rank + 1) * 7]:
            torch.manual_seed(10200 + expert)  # Replicas must have identical weights.
            chunks.append(pack_weights(1, device))
        b1, s1, b2, s2, w13, w2 = (torch.cat(parts, dim=0) for parts in zip(*chunks))
        del chunks
        torch.manual_seed(8111 + rank + t)
        x = torch.randn((t, H), device=device, dtype=BF16)
        logical, w = make_routing(t, 384, 6, rank, device, skew=args.skew, seed=args.seed)
        idx = physical_ids(logical, order)
        policy = e448_policy(t, uniform_batch=not args.skew)
        tag = f"EP64 T={t} skew={args.skew} seed={args.seed}"
        verify_default(moe, x, idx, w, b1, s1, b2, s2, w13, w2, rank, rank * 7, 7, tag, policy)
        out = torch.empty_like(x)

        def run():
            return moe.forward_routed(
                x,
                idx,
                w,
                b1,
                s1,
                inv,
                b2,
                s2,
                inv,
                shared_fn=shared_fp8_fn,
                out=out,
                max_tokens_global=t,
                policy=policy,
            )

        us = bench_graph_us(run, iters=1000 if t <= 64 else 150, group=pg)
        if rank == 0:
            print(f"{tag} routed + shared FP8, max rank graph replay {us:.2f} us", flush=True)
    finally:
        moe.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
