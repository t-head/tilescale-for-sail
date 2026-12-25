"""Greedy single-request Qwen3 Dense / MoE inference from local HF safetensors."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from tilescale.ppu.collectives import allgather
from tilescale.ppu.kernels.native.dynamic import DynamicMoE, ReplicatedDecode
from tilescale.ppu.kernels.native.reduce import AllReduce
from tilescale.ppu.profiler.distributed_timing import latency_summary
from tilescale.ppu.runtime import DistributedContext


def load(root, ctx, capacity):
    from safetensors import safe_open

    cfg = SimpleNamespace(**json.loads((root / "config.json").read_text()))
    rank, world = ctx.rank, ctx.world_size
    d, kv = cfg.head_dim, cfg.num_key_value_heads
    if cfg.model_type not in ("qwen3", "qwen3_moe") or cfg.rope_scaling or cfg.use_sliding_window or cfg.attention_bias:
        raise ValueError("Expected standard bias-free Qwen3 attention without RoPE scaling")
    if cfg.num_attention_heads % world or cfg.num_attention_heads % kv or (kv % world and world % kv):
        raise ValueError("Incompatible TP and grouped-query head counts")
    if cfg.model_type == "qwen3_moe":
        if cfg.num_experts % world or cfg.decoder_sparse_step != 1 or cfg.mlp_only_layers:
            raise ValueError("Expected uniform expert layers and evenly sharded experts")
    elif cfg.intermediate_size % world:
        raise ValueError("Intermediate dimension must divide into equal TP shards")
    heads = cfg.num_attention_heads // world
    local_kv = max(1, kv // world)
    start = rank * kv // world
    with ExitStack() as stack:
        files = {}
        for path in sorted(root.glob("model*.safetensors")):
            handle = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            files.update(dict.fromkeys(handle.keys(), handle))

        def weight(key):
            name = key + ".weight"
            return files[name].get_tensor(name)

        def device(x):
            return x.contiguous().to(ctx.device, dtype=torch.bfloat16)

        embed = device(weight("model.embed_tokens"))
        lm = embed if cfg.tie_word_embeddings else device(weight("lm_head"))
        norm = device(weight("model.norm"))
        layers = []
        for layer in range(cfg.num_hidden_layers):
            prefix = f"model.layers.{layer}."

            def w(key, prefix=prefix):
                return weight(prefix + key)

            def attn(key):
                return w("self_attn." + key)

            q = attn("q_proj").chunk(world)[rank]
            k, v = (attn(name)[start * d : (start + local_kv) * d] for name in ("k_proj", "v_proj"))
            params = SimpleNamespace(
                pre=device(w("input_layernorm")),
                post=device(w("post_attention_layernorm")),
                qkv=device(torch.cat((q, k, v))),
                out=device(attn("o_proj").chunk(world, 1)[rank]),
                q_norm=device(attn("q_norm")),
                k_norm=device(attn("k_norm")),
                cache=embed.new_empty((2, local_kv, capacity, d)),
            )
            if cfg.model_type == "qwen3_moe":
                params.router = device(w("mlp.gate"))
                count = cfg.num_experts // world
                names = [f"mlp.experts.{e}." for e in range(rank * count, (rank + 1) * count)]
                params.w1 = device(torch.stack([torch.cat([w(n + "gate_proj"), w(n + "up_proj")]) for n in names]))
                params.w2 = device(torch.stack([w(n + "down_proj") for n in names]))
            else:
                params.w1 = device(torch.cat([w("mlp." + name).chunk(world)[rank] for name in ("gate_proj", "up_proj")]))
                params.w2 = device(w("mlp.down_proj").chunk(world, 1)[rank])
            layers.append(params)
    return cfg, embed, lm, norm, layers, heads, local_kv


def torch_experts(x, ids, scores, w1, w2, rank):
    """Reference with replicated activations, local experts and FP32 reduction."""
    indices = ids - rank * len(w1)
    row, choice = torch.where((indices >= 0) & (indices < len(w1)))
    out = x.new_zeros((*ids.shape, x.size(1)))
    if len(row):
        idx = indices[row, choice]
        gate, up = torch.bmm(w1[idx], x[row, :, None]).squeeze(-1).float().chunk(2, -1)
        z = (F.silu(gate) * up).to(x.dtype)
        out[row, choice] = torch.bmm(w2[idx], z.unsqueeze(-1)).squeeze(-1)
    result = (out.float() * scores.unsqueeze(-1)).sum(1)
    dist.all_reduce(result)
    return result.to(x.dtype)


class Model:
    def __init__(self, ctx, root, prompt_length, steps):
        self.ctx = ctx
        size = prompt_length + steps
        cfg, self.embed, self.head, self.norm, self.layers, self.heads, self.kv = load(root, ctx, size)
        self.cfg = cfg
        d = cfg.head_dim
        freq = cfg.rope_theta ** (-torch.arange(0, d, 2, device=ctx.device).float() / d)
        angles = torch.outer(torch.arange(size, device=ctx.device).float(), freq).repeat(1, 2)
        self.cos, self.sin = angles.cos().bfloat16(), angles.sin().bfloat16()
        self.reduce, self.moe = {}, {}
        for m in sorted({prompt_length, 1}):
            self.reduce[m] = AllReduce(ctx, m, cfg.hidden_size)
            if cfg.model_type == "qwen3_moe":
                rows = (m + ctx.world_size - 1) // ctx.world_size
                dims = (cfg.num_experts_per_tok, cfg.num_experts // ctx.world_size, cfg.hidden_size, cfg.moe_intermediate_size)
                self.moe[m] = ReplicatedDecode(ctx, *dims) if m == 1 else DynamicMoE(ctx, rows, *dims)

    def routed(self, x, layer, native):
        cfg, ctx = self.cfg, self.ctx
        scores, ids = F.linear(x, layer.router).float().softmax(-1).topk(cfg.num_experts_per_tok)
        if cfg.norm_topk_prob:
            scores /= scores.sum(-1, keepdim=True)
        if not native:
            return torch_experts(x, ids, scores, layer.w1, layer.w2, ctx.rank)
        plan = self.moe[len(x)]
        if len(x) == 1:
            return plan(x, ids, scores, layer.w1, layer.w2)
        pad = plan.tokens * ctx.world_size - len(x)

        def shard(t, value=0):
            return F.pad(t, (0, 0, 0, pad), value=value).chunk(ctx.world_size)[ctx.rank]

        local = plan(shard(x), shard(ids, -1), shard(scores), layer.w1, layer.w2)
        return allgather(local).flatten(0, 1)[: len(x)]

    def __call__(self, tokens, pos, native):
        cfg, d, m = self.cfg, self.cfg.head_dim, len(tokens)
        end = pos + m
        x = F.embedding(tokens, self.embed)

        def norm(y, weight):
            return F.rms_norm(y.float(), weight.shape, eps=cfg.rms_norm_eps).to(weight.dtype) * weight

        def rope(y, weight):
            y = norm(y, weight)
            first, second = y.chunk(2, -1)
            return y * self.cos[pos:end] + torch.cat((-second, first), -1) * self.sin[pos:end]

        def reduce(y):
            if native:
                return self.reduce[m](y, path="one_shot")
            y = y.float()
            dist.all_reduce(y)
            return y.bfloat16()

        for layer in self.layers:
            qkv = F.linear(norm(x, layer.pre), layer.qkv).view(m, -1, d).transpose(0, 1)
            q, k, v = qkv.split([self.heads, self.kv, self.kv])
            q = rope(q, layer.q_norm)
            layer.cache[0, :, pos:end] = rope(k, layer.k_norm)
            layer.cache[1, :, pos:end] = v
            k, v = layer.cache[:, :, :end].repeat_interleave(self.heads // self.kv, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=pos == 0)
            x = x + reduce(F.linear(y.transpose(0, 1).reshape(m, -1), layer.out))
            y = norm(x, layer.post)
            if self.moe:
                x = x + self.routed(y, layer, native)
            else:
                gate, up = F.linear(y, layer.w1).chunk(2, -1)
                x = x + reduce(F.linear(F.silu(gate) * up, layer.w2))
        return F.linear(norm(x[-1:], self.norm), self.head).float()


def generate(model, prompt, steps, native):
    token, pos = prompt, 0
    outputs, times = [], []
    torch.cuda.synchronize()
    for _ in range(steps):
        start = time.perf_counter_ns()
        logits = model(token, pos, native)
        pos += len(token)
        token = logits.argmax(-1)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns() - start) / 1000)
        outputs.append((token, logits))
    return outputs, times


@torch.inference_mode()
def benchmark(ctx, args):
    prompt = torch.tensor(args.prompt, device=ctx.device)
    model = Model(ctx, args.model, len(prompt), args.steps)
    report = {}
    runs = {"torch": [], "tilescale": []}
    for r in range(args.rounds + 1):
        checks = {}
        for name in list(runs)[:: 1 if r % 2 else -1]:
            outputs, times = generate(model, prompt, args.steps, name == "tilescale")
            if r:
                runs[name].append(times)
            checks[name] = torch.cat([token for token, _ in outputs]).tolist()
            if r == 0:
                report[name] = checks[name]
                if name == "tilescale":
                    reference = outputs
                else:
                    report["logit_cosine"] = [F.cosine_similarity(a[1], b[1]).item() for a, b in zip(outputs, reference, strict=True)]
        if r and any(checks[name] != report[name] for name in runs):
            raise AssertionError("Repeated generation changed token IDs")
        if r == 0:
            if not ctx.rank:
                print("CHECK", json.dumps(report), flush=True)
            if report["torch"] != report["tilescale"] or min(report["logit_cosine"]) < 0.99:
                raise AssertionError("Check greedy token IDs and logits before timing")
    for name, samples in runs.items():
        ttft = latency_summary([row[0] for row in samples], ctx.device)
        tpot = latency_summary([t for row in samples for t in row[1:]], ctx.device)
        total = latency_summary([sum(row) for row in samples], ctx.device)
        if not ctx.rank:
            print(name, json.dumps(dict(ttft=ttft, tpot=tpot, tokens_per_s=args.steps * 1e6 / total["p50_us"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--prompt", nargs="+", type=int, default=[9707, 11, 1879, 374, 279, 4221, 315, 9625])
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.steps < 2 or args.rounds < 1:
        parser.error("Require at least two tokens and one measured round")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        with torch.cuda.stream(torch.cuda.Stream()), DistributedContext() as ctx:
            benchmark(ctx, args)
    finally:
        dist.destroy_process_group()
