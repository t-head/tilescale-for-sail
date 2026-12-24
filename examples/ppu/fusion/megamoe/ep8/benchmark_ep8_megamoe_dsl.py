"""Compare the pure TileScale EP8 MegaMoE layer with native Atrex staged on eight PPU 1.5 devices.

Use the Atrex develop/ycb_megamoe_ppu15 checkout at 9a8cedf. Put the checkout
and its python directory on PYTHONPATH and initialize the PPU SDK and sailSHMEM.

    torchrun --standalone --nproc-per-node=8 examples/ppu/fusion/megamoe/ep8/benchmark_ep8_megamoe_dsl.py \
        --routing high-fan-in --samples 160 --replays 16 --output ep8.json

Each sample reports the slowest rank's device time per complete graph replay.
"""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import inspect
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from tilescale.ppu.ep8_routed_experts import COHORT_WIDTH, RESIDENT
from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe
from tilescale.ppu.sailshmem import SailShmem


def check_outputs(outputs, label, reference="atrex-staged"):
    expected = outputs[reference]
    mismatches = {}
    for name, output in outputs.items():
        if not torch.equal(output, expected):
            diff = output.float() - expected.float()
            mismatches[name] = {
                "elements": int((output != expected).sum()),
                "max_abs": float(diff.abs().max()),
                "relative_l2": float(diff.norm() / expected.float().norm().clamp_min(1e-20)),
            }
    # Symmetric storage is freed collectively. All ranks must observe a failure
    # before any one of them exits the plan and enters that collective.
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, mismatches)
    if any(gathered):
        raise AssertionError(f"{label}: per-rank disagreements with {reference}: {gathered}")


def check_staged_routed(partials, routed, label):
    # Reproduce the native final kernel's left-to-right FP32 rank reduction,
    # outside of capture and timing. The original Atrex plan is untouched.
    total = torch.zeros_like(routed)
    for owner in partials:
        total.add_(owner)
    check_outputs({"atrex-staged": total, "tilescale-dsl": routed}, label)


def check_expert_tile_boundaries(dsl, x, weights, local_experts):
    tokens, top = weights.shape
    world = dist.get_world_size()
    slot = torch.arange(top, device=x.device)
    owners = (slot % world) * local_experts + slot // world
    routes = owners.expand(tokens, -1).contiguous()
    other = routes + 2
    references = []
    for ids in (routes, other):
        dsl.core.run(x, ids, weights, *dsl.experts, dsl.routed)
        references.append(dsl.routed.clone())

    # Permute the 32 source tokens so both halves of a mask contain gaps.
    token = dist.get_rank() * tokens + torch.arange(tokens, device=x.device)
    order = (13 * token + 7) % (world * tokens)
    for rows in (15, 16, 17, 31):
        select = (order < rows).unsqueeze(1)
        dsl.core.run(x, torch.where(select, routes, other), weights, *dsl.experts, dsl.routed)
        expected = torch.where(select, references[0], references[1])
        check_outputs({"per-token reference": expected, "mixed routes": dsl.routed}, f"{rows} expert rows", reference="per-token reference")


def expert_slots(ids, local_experts, *, common_expert_tokens=None):
    counts = torch.bincount(ids.reshape(-1).long(), minlength=8 * local_experts).cpu()
    dist.all_reduce(counts)
    by_owner = counts.view(8, local_experts).sum(dim=1)
    if not torch.all(by_owner > 0) or int(by_owner.sum()) != 8 * ids.numel():
        raise AssertionError(f"Expected routed expert work on all eight ranks, got {by_owner.tolist()}")
    if common_expert_tokens is not None and not torch.all(counts[::local_experts] == common_expert_tokens):
        raise AssertionError(
            f"Expected {common_expert_tokens} tokens at the first expert of each rank, got {counts[::local_experts].tolist()}"
        )
    return by_owner.tolist()


def main():
    from atrex.api import ppu_decode_mega_moe as mega
    from op_test.run_ppu_megamoe_distributed import _prewarm, _production_weights, _timing_summary

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--varied-expert-scales", action="store_true", help="Use reproducible nonuniform MXFP4 weight scales")
    parser.add_argument(
        "--routing",
        choices=("distributed", "high-fan-in"),
        default="distributed",
        help="With high-fan-in, every token selects one expert on each rank plus two data-dependent experts",
    )
    parser.add_argument("--samples", type=int, default=36)
    parser.add_argument("--replays", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1 or args.replays < 1 or int(os.environ.get("WORLD_SIZE", 0)) != 8:
        parser.error("Use positive sample/replay counts and exactly eight ranks")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("cpu:gloo,cuda:nccl", timeout=timedelta(minutes=12))
    if dist.get_rank() != rank or torch.cuda.get_device_properties(rank).name.strip() != "ZW-M890P":
        raise RuntimeError("Requires one local EP8 group on PPU 1.5")
    _prewarm(rank, device)
    weights = _production_weights(rank, device)
    if args.varied_expert_scales:
        scale_rng = torch.Generator(device=device).manual_seed(2911 + rank)
        for scales in (weights.w_gate_up_scale, weights.w_down_scale):
            # Adjacent K32 groups occupy the low and high bytes of each scale pair.
            low, high = (torch.randint(118, 121, scales.shape, generator=scale_rng, device=device, dtype=torch.int32) for _ in range(2))
            scales.copy_(low | (high << 8))
    high_fan_in = args.routing == "high-fan-in"
    if high_fan_in:
        weights.router_weight[:, 0] = 0
        weights.router_weight[:: mega.LOCAL_EXPERTS, 0] = -3
    solution = mega._solution()
    ep = {"ep": mega._ep(rank, 8, dist.group.WORLD)}
    gen = torch.Generator(device=device).manual_seed(823 + rank)
    x = (torch.randn((4, 4096), device=device, generator=gen) * 0.125).bfloat16()
    x[:, 0] = -8
    with ExitStack() as stack:
        session = stack.enter_context(SailShmem(device))
        staged, _ = solution.build("atrex-staged", ep, mega._inputs(x, weights), persistent=False)
        staged_ids = solution.LAST["ids"]
        staged_weights = solution.LAST["w"]
        # The pinned native plan captures its rank partials. Read that tensor
        # without adding a kernel to the timed forward.
        staged_call = inspect.getclosurevars(staged).nonlocals["_call"]
        staged_partials = inspect.getclosurevars(staged_call).nonlocals["pb_l"].view(8, *x.shape)
        dsl = create_megamoe(MegaMoEConfig.atrex(8), weights=weights, session=session, stack=stack)
        calls = {"atrex-staged": lambda: staged()["hidden_out"], "tilescale-dsl": lambda: dsl(x)}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graphs, outputs = {}, {}
        for name, call in calls.items():
            dist.barrier()
            with torch.cuda.stream(stream):
                call()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs[name] = call()
            graphs[name] = graph
        names = tuple(graphs)
        orders = [order[i:] + order[:i] for order in (names, names[::-1]) for i in range(len(names))]
        # Exercise different payloads and routing epochs on the same captured graphs.
        saved = x.clone()
        generation_slots = []
        local_widths = []
        replay_cases = []
        hot_tokens = 8 * x.shape[0] if high_fan_in else None
        for step in range(6 if high_fan_in else 4):
            x.copy_(saved)
            # Suppress the eight hot experts for one replay, then restore them
            # without rebuilding the plan or recapturing either graph.
            suppress_hot = high_fan_in and step == 4
            x[:, 0] = 8 if suppress_hot else -8
            x[:, 1:].mul_((-1) ** step).add_(step / 64)
            torch.cuda.synchronize()
            for graph in graphs.values():
                dist.barrier()
                if step == 2 and rank == 7:
                    time.sleep(0.002)
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
            check_staged_routed(staged_partials, dsl.routed, f"FP32 routed generation {step}")
            check_outputs({"atrex-staged": staged_ids, "tilescale-dsl": dsl.ids}, f"router IDs {step}")
            check_outputs({"atrex-staged": staged_weights, "tilescale-dsl": dsl.weights}, f"router weights {step}")
            check_outputs(outputs, f"generation {step}")
            generation_slots.append(expert_slots(staged_ids, mega.LOCAL_EXPERTS, common_expert_tokens=0 if suppress_hot else hot_tokens))
            replay_cases.append((x.clone(), outputs["atrex-staged"].clone()))
            state = dsl.core.state
            local_widths.append(min(int(state[COHORT_WIDTH]), max(1, int(state[RESIDENT]) - 1)))
        # Queue changing inputs without a host barrier between epochs.
        # The slow rank exercises skew while results are still in flight.
        stream.wait_stream(torch.cuda.current_stream())
        dist.barrier()
        if rank == 7:
            time.sleep(0.002)
        replay_outputs = []
        with torch.cuda.stream(stream):
            for sample_x, _ in replay_cases:
                x.copy_(sample_x)
                graphs["tilescale-dsl"].replay()
                replay_outputs.append(outputs["tilescale-dsl"].clone())
        stream.synchronize()
        for step, ((_, expected), result) in enumerate(zip(replay_cases, replay_outputs)):
            check_outputs({"atrex-staged": expected, "tilescale-dsl": result}, f"queued generation {step}")

        # Interleave the standalone raw-input routed API and the next
        # full-layer replay on the same symmetric workspace.
        dsl.core.run(x, staged_ids, staged_weights, *dsl.experts, dsl.routed)
        torch.cuda.synchronize()
        check_staged_routed(staged_partials, dsl.routed, "standalone routed forward")

        # External routers can repeat an expert. Moving a unit weight to
        # an alias must still read the original expert output.
        unit = torch.zeros_like(staged_weights)
        unit[:, 0] = 1
        dsl.core.run(x, staged_ids, unit, *dsl.experts, dsl.routed)
        first_expert = dsl.routed.clone()
        repeated = staged_ids.clone()
        repeated[:, 1:3] = staged_ids[:, :1]
        unit.zero_()
        unit[:, 2] = 1
        dsl.core.run(x, repeated, unit, *dsl.experts, dsl.routed)
        torch.cuda.synchronize()
        check_outputs({"first expert": first_expert, "repeated expert": dsl.routed}, "standalone duplicate IDs", reference="first expert")
        check_expert_tile_boundaries(dsl, x, staged_weights, mega.LOCAL_EXPERTS)
        x.copy_(saved)
        label = args.routing
        torch.cuda.synchronize()
        local = {name: [] for name in names}
        for _ in range(4):
            for graph in graphs.values():
                dist.barrier()
                with torch.cuda.stream(stream):
                    graph.replay()
                stream.synchronize()
            check_outputs(outputs, label)
        counts = expert_slots(staged_ids, mega.LOCAL_EXPERTS, common_expert_tokens=hot_tokens)
        for sample in range(args.samples):
            for name in orders[sample % len(orders)]:
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                dist.barrier()
                with torch.cuda.stream(stream):
                    start.record()
                    for _ in range(args.replays):
                        graphs[name].replay()
                    stop.record()
                stop.synchronize()
                local[name].append(start.elapsed_time(stop) * 1000 / args.replays)
        check_outputs(outputs, f"{label} after timing")
        check_staged_routed(staged_partials, dsl.routed, "FP32 routed after timing")
        check_outputs({"atrex-staged": staged_ids, "tilescale-dsl": dsl.ids}, "router IDs after timing")
        check_outputs({"atrex-staged": staged_weights, "tilescale-dsl": dsl.weights}, "router weights after timing")
        cohort_widths = [None] * 8
        dist.all_gather_object(cohort_widths, local_widths)
        gathered = [None] * 8
        dist.all_gather_object(gathered, local)
        if rank == 0:
            samples = {name: list(map(max, zip(*(entry[name] for entry in gathered)))) for name in names}
            summary = {name: _timing_summary(values) for name, values in samples.items()}
            workloads = {label: {"expert_slots_per_rank": counts, "summary": summary, "samples_us": samples}}
            print(label, json.dumps(summary), flush=True)
        torch.cuda.synchronize()
        dist.barrier()
        graphs.clear()
    if rank == 0:
        report = {
            "device": "8 x ZW-M890P",
            "tokens_per_rank": 4,
            "hidden": mega.HIDDEN_SIZE,
            "intermediate": mega.INTERMEDIATE_SIZE,
            "experts": mega.NUM_EXPERTS,
            "top_k": mega.TOP_K,
            "samples": args.samples,
            "replays": args.replays,
            "workloads": workloads,
            "weight_scales": "varied_e8m0_118_120" if args.varied_expert_scales else "atrex_fixture",
            "correctness_generation_slots": generation_slots,
            "queued_generations_checked": len(replay_cases),
            "standalone_routed_checked": True,
            "duplicate_route_checked": True,
            "expert_tile_rows_checked": [15, 16, 17, 31],
            "cohort_widths_by_rank_and_generation": cohort_widths,
            "core_check": "exact FP32 against Atrex staged rank partials",
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
