"""Output-first routed operators. Importing this module does not load a driver."""


def mega_moe(out, l1, l2, plan, *, x, topk_idx, topk_weights, taken=None, **options):
    """Run one routed layer and return the caller's BF16 output.

    Construct a plan with create_megamoe and prepare the projections once
    with pack_experts. No per-call packing, allocation of a plan, or device
    probing. For ATREX full layers call the plan directly with router weights.
    Backend-specific keyword arguments go to the selected plan unchanged.
    """
    return plan(x, topk_idx, topk_weights, l1, l2, taken, out, **options)


def pack_experts(config, l1, l2, *, group=None, placement=None):
    """Convert two raw MXFP4 checkpoint pairs into this plan's native layout.

    Input per projection is (uint8/int8 packed E2M1 [E,N,K/2], uint8 UE8M0
    [E,N,K/32]). FC1 stores all gate rows followed by all up rows. Call once
    per layer outside graph capture. Only Qwen4.5 performs a collective:
    original owners are linear, then slot i on rank r owns expert EP*i+r.
    EP32 accepts a per-layer slot-major placement (768 logical IDs, -1
    for unused slots). Its packed FC1 tuple also carries the rank-local LUT.
    With row12s, the projections may use lossless 4-bit scale offsets.
    The packed pair is specific to the selected configuration.
    Never pass already packed tensors through this function.
    """
    if config.activation == "situ" and config.ep_size == 32:
        from .ep32 import pack

        return pack(l1, l2, group=group, placement=placement, row12s=config.ep32_row12s)
    if placement is not None:
        raise ValueError("Only EP32 SiTU accepts a placement")
    if config.mode != "routed":
        raise ValueError("ATREX full layers use their own weight preparation")
    import torch

    if config.activation == "situ":
        from ..ep16.qwen45 import pack

        return pack(l1, l2, group=group)

    h, i, e = config.hidden, config.intermediate, config.local_experts
    device = l1[0].device
    for (w, s), n, k in ((l1, 2 * i, h), (l2, h, i)):
        if (
            w.shape != (e, n, k // 2)
            or w.dtype not in (torch.int8, torch.uint8)
            or s.shape != (e, n, k // 32)
            or s.dtype != torch.uint8
            or w.device != device
            or s.device != device
        ):
            raise ValueError(f"Expected raw MXFP4 ({e}, {n}, {k}) with uint8 K32 scales on {device}")

    def interleave(t):
        return t.reshape(e, 2, i, -1).transpose(1, 2).contiguous().view(e, 2 * i, -1)

    def convert(w, s):
        w = w.contiguous().view(torch.uint8)
        s = s.contiguous()
        if config.ep_size == 64 and config.ep64_activation_bits == 8:
            from ..ep64.weights import pack_mxfp4_v5

            data, scales, inv_scale = pack_mxfp4_v5(w, s)
            return data.view(torch.uint8).view(-1, 128), scales, inv_scale
        # Adjacent K32 scale bytes form one K64 word. N is the fast axis.
        scales = s.view(torch.uint16).transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2)
        return w, scales

    return convert(*map(interleave, l1)), convert(*l2)
