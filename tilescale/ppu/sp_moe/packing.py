"""SP-MoE W4A8 and dense FP8 PTPC weight packets."""

from math import isfinite

import torch

from .schedule import check_dimensions


def _check(t, device, shape, dtype, align=1):
    if not (
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype == dtype
        and t.shape == shape
        and t.is_contiguous()
        and not t.is_neg()
        and not t.is_conj()
        and t.data_ptr() % align == 0
    ):
        raise ValueError(f"Expected contiguous {shape}, {dtype}, alignment {align} on {device}")


def interleave_plan(ep, rank, local):
    """Return the local permutation and the send/receive counts for all-to-all."""

    # The contiguous shard can contain a different number of slots for
    # each destination. Source order on receive is already logical order.
    def slots(src, dst):
        return range((dst - src * local) % ep, local, ep)

    order = [i for dst in range(ep) for i in slots(rank, dst)]
    send = [len(slots(rank, dst)) for dst in range(ep)]
    recv = [len(slots(src, rank)) for src in range(ep)]

    return order, send, recv


def interleave(weights, group):
    """Exchange contiguous shards so slot j at rank r owns expert j * EP + r."""
    order, send, recv = interleave_plan(group.size(), group.rank(), weights[0][0].size(0))
    order = torch.tensor(order, dtype=torch.int64, device=weights[0][0].device)

    def exchange(x):
        from torch import distributed as dist

        y = torch.empty_like(x)
        dist.all_to_all_single(y, x.index_select(0, order), recv, send, group=group)
        return y

    return tuple(tuple(exchange(x) for x in pair) for pair in weights)


def _channels(tensor, first):
    # N128 packets contain two N64 halves. W1 interleaves 32 gate
    # channels and their matching up channels in each half.
    n, width = tensor.shape[-2:]
    if first:
        tensor = tensor.reshape(-1, 2, n // 64, 32, width).transpose(1, 2)
    return tensor.reshape(-1, n // 128, 2, 4, 2, 8, width)


def _packet(pair, n, k, first, shared, device, experts):
    weight, scale = pair
    batch = () if shared else (experts,)
    _check(weight, device, (*batch, n, k if shared else k // 2), torch.float8_e4m3fn if shared else torch.uint8)
    _check(scale, device, (*batch, n, 1 if shared else k // 32), torch.float32 if shared else torch.uint8)
    w = _channels(weight.view(torch.uint8), first)
    groups, tiles = n // 128, k // 64
    if shared:
        # Two K32 E4M3 fragments per half, in MMA B register order.
        matrix = w.unflatten(-1, (tiles, 2, 2, 4, 4)).permute(0, 1, 6, 2, 7, 3, 5, 9, 4, 8, 10)
        return matrix.contiguous().view(groups, tiles, 8192), scale

    low, high = (int(v) for v in torch.aminmax(scale))
    if low < 1 or high > 254 or high - low > 26:
        raise ValueError("W4A8 requires E8M0 codes 1..254 with a spread of at most 26")
    # Rebase into E5M2's lossless interval. Apply the inverse once per row.
    shift = max(114 - low, min(0, 140 - high))
    inverse = 2.0 ** (-shift)
    sf = _channels(scale, first).unflatten(-1, (tiles, 2)).permute(0, 1, 6, 2, 5, 3, 4, 7)
    sf = sf.contiguous().view(experts, groups, tiles, 256)
    if shift:
        sf = (sf.short() + shift).byte()
    matrix = w.unflatten(-1, (tiles, 2, 4, 4)).permute(0, 1, 6, 2, 3, 5, 8, 7, 4, 9)
    matrix = matrix.contiguous().view(experts, groups, tiles, 4096)
    base = sf.amin(dim=(2, 3))
    if int((sf.amax(dim=(2, 3)) - base).amax()) > 3:
        return torch.cat((matrix, sf), dim=-1).flatten(2), inverse

    body = groups * tiles * 4160
    result = w.new_empty((experts, body + ((groups + 31) // 32) * 128))
    packets = result[:, :body].view(experts, groups, tiles, 4160)
    packets[..., :4096].copy_(matrix)
    delta = (sf - base[..., None, None]).view(experts, groups, tiles, 2, 4, 32)
    a, b, c, d = delta.unbind(-2)
    packets[..., 4096:].copy_((a | (b << 2) | (c << 4) | (d << 6)).flatten(-2))
    footer = result[:, body:].view(torch.int32)
    footer[:, :groups].copy_(base.int() * 0x01010101)
    footer[:, groups:].zero_()
    return result, inverse


def transform_weights_for_sp_moe(l1_weights, l2_weights, activation="swiglu"):
    """Pack each W4A8 projection independently, or pack an FP8 shared expert."""
    if activation != "swiglu":
        raise ValueError("Only SwiGLU is supported")
    for pair in (l1_weights, l2_weights):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2 or not all(isinstance(t, torch.Tensor) for t in pair):
            raise ValueError("Expected (values, scales) pairs")
    one, two = l1_weights[0], l2_weights[0]
    if one.is_cuda and torch.cuda.is_current_stream_capturing():
        raise ValueError("Pack weights outside graph capture")
    shared = one.dtype == torch.float8_e4m3fn
    if one.ndim != (2 if shared else 3) or two.ndim != one.ndim or not one.numel():
        raise ValueError("Expected two dense matrices or two routed expert batches")
    h, width = two.shape[-2:]
    i = width if shared else width * 2
    check_dimensions(h, i)
    args = (shared, one.device, 1 if shared else one.size(0))
    return _packet(l1_weights, 2 * i, h, True, *args), _packet(l2_weights, h, i, False, *args)


def validate(pair, n, k, device, experts=None):
    if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not isinstance(pair[0], torch.Tensor):
        raise ValueError("Expected a transformed weight pair")
    w, sf = pair
    g, tiles = n // 128, k // 64
    if experts is None:
        _check(w, device, (g, tiles, 8192), torch.uint8, 16)
        _check(sf, device, (n, 1), torch.float32, 8)
    else:
        if type(sf) not in (float, int) or not isfinite(sf) or not 1.401298464324817e-45 <= sf <= 3.4028234663852886e38:
            raise ValueError("Expected a finite positive FP32 inverse scale")
        dims = (experts, g * tiles * 4160 + ((g + 31) // 32) * 128) if w.ndim == 2 else (experts, g, tiles * 4352)
        _check(w, device, dims, torch.uint8, 16)
    return w, sf
