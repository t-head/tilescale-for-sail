"""Hardware-independent contract checks. Run directly with PYTHONPATH=."""

from contextlib import nullcontext
from dataclasses import replace
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe, select_schedule


class TestMegaMoE(unittest.TestCase):
    def test_legacy_profiles(self):
        local = MegaMoEConfig.atrex(8)
        fabric = MegaMoEConfig.atrex(16)
        self.assertEqual(local.kernel_dims, (8, 4, 4096, 1024, 64, 10))
        self.assertEqual(fabric.kernel_dims, (16, 4, 4096, 1024, 32, 10))
        self.assertEqual(select_schedule(local).blocks, 192)
        self.assertEqual(select_schedule(fabric).blocks, 156)
        self.assertEqual(select_schedule(fabric, "balanced").blocks, 117)
        with self.assertRaises(ValueError):
            select_schedule(local, "balanced")
        with self.assertRaises(ValueError):
            replace(fabric, hidden=5120)

    def test_routed_profiles(self):
        for n, name in [(4, "tiny"), (64, "affinity"), (256, "swap128"), (4096, "staged")]:
            cfg = MegaMoEConfig.rsinfer(n)
            self.assertEqual(select_schedule(cfg).backend, name)
            self.assertEqual(select_schedule(cfg, "staged").backend, "staged")
        large = MegaMoEConfig.rsinfer(256)
        self.assertEqual(select_schedule(large, "pair8").min_blocks_per_sm, 5)
        self.assertEqual(large.packet_words, 692)
        for delta in (
            dict(hidden=4096),
            dict(intermediate=1024),
            dict(num_experts=512),
            dict(top_k=10),
            dict(activation_clamp=0),
            dict(ep_size=16),
            dict(capacity=128),
        ):
            cfg = replace(large, **delta)
            self.assertNotIn(select_schedule(cfg).backend, ("tiny", "affinity", "swap128", "pair8"))
            with self.assertRaises(ValueError):
                select_schedule(cfg, "pair8")

    def test_load_based_projection(self):
        # These shapes share the physical route layout but differ in FC1/FC2 dimensions.
        for hidden, intermediate, top, capacity, rows in (
            (4096, 1024, 10, 4, 16),
            (4096, 1024, 10, 64, 32),
            (4096, 1024, 10, 256, 32),
            (5120, 2304, 6, 16, 32),
            (5120, 2304, 6, 32, 32),
            (5120, 2304, 6, 24, 16),
            (5120, 2304, 6, 128, 32),
            (4096, 1536, 6, 103, 16),
            (4096, 1536, 6, 104, 32),
        ):
            cfg = MegaMoEConfig(8, hidden, intermediate, 416, top, capacity)
            with self.subTest(cfg=cfg):
                plan = select_schedule(cfg)
                self.assertEqual(plan.tile_rows, rows)
                self.assertTrue(plan.uses_process_group)
                self.assertEqual(plan, select_schedule(cfg, "pipeline"))
                self.assertEqual(plan, select_schedule(cfg, f"m{rows}"))
                self.assertEqual(select_schedule(cfg, "staged").tile_rows, 0)
        cfg = MegaMoEConfig.rsinfer(128)
        self.assertEqual(select_schedule(replace(cfg, num_experts=1024)).tile_rows, 16)
        self.assertEqual(select_schedule(cfg, "m16").tile_rows, 16)
        self.assertEqual(select_schedule(cfg, "m32").tile_rows, 32)

    def test_short_rsinfer_overrides(self):
        for cap in (16, 32):
            cfg = MegaMoEConfig.rsinfer(cap)
            self.assertEqual(select_schedule(cfg), select_schedule(cfg, "m32"))
            self.assertEqual(select_schedule(cfg, "m16").tile_rows, 16)
            self.assertEqual(select_schedule(cfg, "dma").backend, "dma_narrow")
            self.assertEqual(select_schedule(replace(cfg, num_experts=512)).tile_rows, 16)

    def test_projection_bounds(self):
        cfg = MegaMoEConfig.rsinfer(128)
        for delta in (
            dict(hidden=256),
            dict(intermediate=256),
            dict(hidden=4224),
            dict(intermediate=2368),
            dict(intermediate=2176),
            dict(top_k=5),
        ):
            shape = replace(cfg, **delta)
            with self.subTest(shape=shape):
                self.assertEqual(select_schedule(shape).backend, "staged")
                for profile in ("pipeline", "m16", "m32"):
                    with self.assertRaises(ValueError):
                        select_schedule(shape, profile)
        # Alignment applies to the complete packet, including route metadata.
        self.assertEqual(select_schedule(replace(cfg, hidden=4352, top_k=5)).tile_rows, 32)
        for shape in (replace(cfg, ep_size=16), replace(cfg, capacity=257)):
            self.assertEqual(select_schedule(shape).backend, "staged")
            self.assertEqual(select_schedule(shape, "pipeline").tile_rows, 32)
        for ep in (8, 16):
            with self.assertRaises(ValueError):
                select_schedule(MegaMoEConfig.atrex(ep), "pipeline")

    def test_specialized_transport_precedence(self):
        for t in (4, 64, 256):
            cfg = MegaMoEConfig.rsinfer(t)
            self.assertFalse(select_schedule(cfg).uses_process_group)
            self.assertTrue(select_schedule(cfg, "pipeline").uses_process_group)
            self.assertTrue(select_schedule(cfg, "staged").uses_process_group)
        self.assertFalse(select_schedule(MegaMoEConfig.rsinfer(256), "pair8").uses_process_group)

    def test_dma_dispatch(self):
        base = MegaMoEConfig(8, 4096, 1024, 416, 10, 256)
        for shape, backend, rows in (
            (base, "dma_queue", 64),
            (replace(base, num_experts=512), "dma_queue", 48),
            (MegaMoEConfig.rsinfer(128), "dma_queue", 48),
            (replace(base, capacity=64), "dma_narrow", 16),
            (MegaMoEConfig.rsinfer(16), "dma_narrow", 16),
            (replace(base, capacity=4), "dma_narrow", 16),
            (replace(base, capacity=8), "dma", 16),
            (replace(base, hidden=4352, top_k=5), "dma", 32),
            (replace(base, top_k=16), "dma", 32),
        ):
            with self.subTest(shape=shape):
                plan = select_schedule(shape, "dma")
                self.assertEqual((plan.backend, plan.tile_rows), (backend, rows))
                self.assertFalse(plan.uses_process_group)
                self.assertEqual(select_schedule(shape, backend), plan)
                self.assertTrue(select_schedule(shape).uses_process_group)
        for delta in (dict(ep_size=16), dict(capacity=257), dict(top_k=18), dict(intermediate=1088), dict(hidden=4224), dict(top_k=5)):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                select_schedule(replace(base, **delta), "dma")
        with self.assertRaises(ValueError):
            select_schedule(base, "dma_narrow")
        with self.assertRaises(ValueError):
            select_schedule(MegaMoEConfig.atrex(8), "dma")

    def test_dma_window(self):
        # Model the final source rank so its DMA range ends at the allocation boundary.
        torch, ipc = Mock(), Mock()
        rank = 7
        addresses = [(i + 1) << 32 for i in range(8)]
        torch.distributed.get_world_size.return_value = 8
        torch.distributed.get_rank.return_value = rank
        torch.device.return_value = SimpleNamespace(type="cuda", index=0)
        torch.empty.side_effect = lambda shape, **kwargs: SimpleNamespace(shape=shape, data_ptr=lambda: 0)
        torch.tensor.return_value.data_ptr.return_value = 1024
        ipc.allocate.side_effect = lambda dev, size: nullcontext((addresses[rank], b"handle"))
        ipc.open.side_effect = lambda dev, addr: nullcontext(addr)

        def gather(out, value, group):
            out[:] = addresses if value == b"handle" else [value] * len(out)

        torch.distributed.all_gather_object.side_effect = gather
        name = "tilescale.ppu.megamoe.routed"
        with patch.dict(
            sys.modules,
            {"torch": torch, "torch.distributed": torch.distributed, "tilescale.ppu.ipc": SimpleNamespace(IpcRuntime=lambda sdk: ipc)},
        ):
            spec = importlib.util.find_spec(name)
            runtime = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runtime)
            sys.modules[name] = runtime
            with patch.object(runtime, "_library") as library:
                library.return_value.ep8_init_peer_return.return_value = 0
                for t, mode in ((4, 1), (8, 3), (16, 1), (64, 1), (128, 2), (256, 2)):
                    cfg = MegaMoEConfig(8, 4096, 1024, 416, 10, t)
                    op = create_megamoe(cfg, group="group", device="cuda", profile="dma")
                    self.assertEqual(op.args.dma_dispatch, mode)
                    self.assertTrue(op.peer_return and op.args.direct_fc2 and op.dma_dispatch)
                    self.assertEqual(len(op.dma_streams), 7)
                    self.assertEqual(op.buffers["fc2"].shape, (0,))
                    packet = t * 4 * cfg.packet_words
                    if mode == 2:
                        packet = (t * 4 * (512 + 32 + 5) + 4095) // 4096 * 4096
                    self.assertEqual(op.dma_bytes, packet)
                    size = ipc.allocate.call_args.args[1]
                    self.assertEqual(op.args.send + packet, addresses[rank] + size)
                    self.assertEqual(op.dma_destinations, [a + size - packet for a in addresses[:rank]])
                    op.close()

    def test_projection_workspace(self):
        # Exercise the actual factory without loading torch or a compiler.
        torch = Mock()
        torch.distributed.get_world_size.return_value = 8
        torch.distributed.get_rank.return_value = 0
        torch.device.return_value = SimpleNamespace(type="cuda", index=0)
        torch.empty.side_effect = lambda shape, **kwargs: SimpleNamespace(shape=shape, data_ptr=lambda: 0)

        def gather(plans, plan, group):
            plans[:] = [plan] * len(plans)

        torch.distributed.all_gather_object.side_effect = gather
        name = "tilescale.ppu.megamoe.routed"
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": torch.distributed}):
            spec = importlib.util.find_spec(name)
            runtime = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runtime)
            sys.modules[name] = runtime
            with patch.object(runtime, "_library") as library:
                cfg = MegaMoEConfig(8, 4096, 1024, 416, 10, 64)
                for profile in ("auto", "staged", "m16", "m32", "pipeline"):
                    op = create_megamoe(cfg, group="group", device="cuda", profile=profile)
                    plan = select_schedule(cfg, profile)
                    library.assert_called_with(cfg, plan)
                    self.assertFalse(op.peer_return or op.peer_dispatch or op.dma_dispatch)
                    self.assertEqual(op.buffers["recv"].shape, (8 * cfg.capacity, cfg.packet_words))
                    self.assertEqual(op.buffers["fc2"].shape, (cfg.max_rows, cfg.hidden))
                    expected = (cfg.max_rows, 2 * cfg.intermediate) if profile == "staged" else (0,)
                    self.assertEqual(op.buffers["fc1"].shape, expected)

    def test_invalid_inputs(self):
        for delta in (
            dict(hidden=5130),
            dict(intermediate=2303),
            dict(top_k=33),
            dict(ep_size=0),
            dict(num_experts=415),
            dict(capacity=4097),
            dict(top_k=True),
            dict(activation_clamp=float("nan")),
            dict(activation_clamp=-1),
            dict(hidden=2**28),
            dict(mode="unknown"),
        ):
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                replace(MegaMoEConfig.rsinfer(4), **delta)

    def test_workspace_upper_bound(self):
        # All ranks may send all tokens to the same set of distinct experts.
        for config in (MegaMoEConfig.rsinfer(4), MegaMoEConfig.rsinfer(256), MegaMoEConfig(16, 4096, 1024, 512, 10, 17)):
            tokens = config.capacity * config.ep_size
            for live in (0, 1, 15, 16, 17, tokens - 1, tokens):
                counts = [live] * min(config.local_experts, config.top_k)
                self.assertLessEqual(sum((n + 15) // 16 * 16 for n in counts), config.max_rows)

    def test_constructor_bindings(self):
        ep8, ep16, routed = Mock(), Mock(), Mock()
        with patch.dict(
            sys.modules,
            {
                "tilescale.ppu.ep8_megamoe": SimpleNamespace(DslMegaMoE=ep8),
                "tilescale.ppu.ep16": SimpleNamespace(MegaMoE=ep16),
                "tilescale.ppu.megamoe.routed": SimpleNamespace(RoutedExperts=routed),
            },
        ):
            session = SimpleNamespace(world=8)
            plan = create_megamoe(MegaMoEConfig.atrex(8), session=session, weights="w", stack="s")
            ep8.assert_called_once_with("w", session, "s")
            self.assertIs(plan, ep8.return_value)
            plan = create_megamoe(MegaMoEConfig.atrex(16), group="g", device="d", profile="balanced")
            ep16.assert_called_once_with(group="g", device="d", profile="balanced")
            self.assertIs(plan, ep16.return_value)
            cfg = MegaMoEConfig.rsinfer(64)
            plan = create_megamoe(cfg, group="g")
            routed.from_config.assert_called_once_with(cfg, select_schedule(cfg), "g", None)
            self.assertIs(plan, routed.from_config.return_value)
            with self.assertRaises(ValueError):
                create_megamoe(cfg, weights="w")
            with self.assertRaises(ValueError):
                create_megamoe(MegaMoEConfig.atrex(8))


if __name__ == "__main__":
    unittest.main()
