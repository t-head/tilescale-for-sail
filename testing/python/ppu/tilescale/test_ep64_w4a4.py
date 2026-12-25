"""CPU tests of the EP64 W4A4 ABI and launch ordering. No device code runs here."""

from contextlib import nullcontext
from dataclasses import replace
import importlib
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, create_autospec, patch

import torch

from tilescale.ppu.ep64.weights import view_mxfp4_projection
from tilescale.ppu.ep64 import w4a4_policy
from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe, select_schedule


class TestEP64MXFP4(unittest.TestCase):
    def test_policy_boundaries(self):
        for rows in range(1537):
            schedule = w4a4_policy(rows)
            self.assertEqual(schedule.tile_rows, 32 if rows <= 20 else 64 if rows <= 48 else 128)
            self.assertEqual(schedule.dispatch_blocks, 48 if rows <= 48 else 16 if rows <= 64 else 88)
            self.assertEqual(schedule.gather_head, 4 if rows >= 256 else 0)
            self.assertEqual(w4a4_policy(rows, shared=True).gather_head, 0)
            self.assertEqual(schedule.register_fc1, rows in (512, 1024))
            self.assertEqual(schedule.unroll_fc2, 21 <= rows <= 48 or rows >= 65)
            self.assertEqual(schedule.unroll_fc1, 21 <= rows <= 48 or 65 <= rows <= 512)
            split = w4a4_policy(rows, projection_schedule="overlap")
            if rows < 512:
                self.assertEqual(split, schedule)
            else:
                self.assertEqual((split.projection_schedule, split.gather_head, split.register_fc1), ("overlap", 0, False))
        for rows in (-1, 1537, True, 4.5):
            with self.assertRaises(ValueError):
                w4a4_policy(rows)
        with self.assertRaises(ValueError):
            w4a4_policy(512, projection_schedule="invalid")

    def test_opt_in(self):
        self.assertEqual(MegaMoEConfig.rsinfer_ep64().ep64_activation_bits, 8)
        cfg = MegaMoEConfig.rsinfer_ep64(1536, activation_bits=4)
        self.assertEqual(select_schedule(cfg).backend, "ep64")
        self.assertEqual(cfg.max_rows, 590592)
        for cap in (16, 17, 512, 1024, 1536):
            limit = replace(cfg, capacity=cap).max_rows
            # Six near-full experts and a spill into the seventh expert.
            loads = [64 * cap - 127] * 6 + [6 * 127]
            for bm in (32, 64, 128):
                self.assertLessEqual(sum((x + bm - 1) // bm * bm for x in loads), limit)
        for delta in (
            dict(capacity=1537),
            dict(capacity=15),
            dict(top_k=4),
            dict(ep64_activation_bits=8),
            dict(ep64_activation_bits=2),
            dict(activation_clamp=0.0),
            dict(ep_size=8),
        ):
            with self.assertRaises(ValueError):
                replace(cfg, **delta)
        runtime = Mock()
        mod = SimpleNamespace(TileScaleEp64W4A4MegaMoE=runtime)
        group = object()

        def gather(peers, settings, group):
            self.assertEqual(settings, (4, False, 1536))
            peers[:] = [settings] * 64
            peers[63] = other

        other = (4, False, 1536)
        with (
            patch.dict(sys.modules, {"tilescale.ppu.ep64.w4a4": mod}),
            patch.multiple(
                torch.distributed,
                is_initialized=lambda: True,
                get_world_size=lambda g: 64,
                get_rank=lambda g: 12,
                all_gather_object=gather,
            ),
        ):
            self.assertIs(create_megamoe(cfg, group=group, device="cuda:4"), runtime.return_value)
            for mismatch in ((8, False, 1536), (4, False, 1024)):
                other = mismatch
                with self.assertRaisesRegex(ValueError, "matching activation"):
                    create_megamoe(cfg, group=group, device="cuda:4")
            runtime.assert_called_once_with("cuda:4", 12, group, 1536)

    def test_scale_abi(self):
        n, k = 32, 256
        w = torch.randint(256, (7, n, k // 2), dtype=torch.uint8)
        raw = torch.randint(256, (7, n, k // 32), dtype=torch.uint8)
        slab = raw.unflatten(-1, (-1, 2)).transpose(1, 2).contiguous()
        sf = slab.view(torch.uint16).squeeze(-1).transpose(1, 2)
        v, s = view_mxfp4_projection(w, sf, n, k, w.device)
        self.assertEqual(v.data_ptr(), w.data_ptr())
        self.assertEqual(s.data_ptr(), slab.data_ptr())
        self.assertEqual(v.shape, (7 * n, k // 2))
        self.assertEqual(s.shape, (7 * (k // 64), n))
        unpacked = s.view(7, k // 64, n).transpose(1, 2).int()
        self.assertTrue(torch.equal(unpacked & 255, raw[..., ::2].int()))
        self.assertTrue(torch.equal(unpacked >> 8, raw[..., 1::2].int()))
        for bad_w, bad_sf in ((w, sf.contiguous()), (w, slab), (w[:, :, ::2], sf), (w.int(), sf)):
            with self.assertRaises(ValueError):
                view_mxfp4_projection(bad_w, bad_sf, n, k, w.device)

    def test_host_sequence(self):
        # Import lazily without the accelerator runtime, and exercise actual workspace sizing.
        import tilescale.ppu.ep64 as ep64

        language = SimpleNamespace(language=object())
        modules = {"tilelang": SimpleNamespace(ppu=language), "tilelang.ppu": language}
        with patch.dict(sys.modules, modules), patch.dict(vars(ep64)):
            w = importlib.import_module("tilescale.ppu.ep64.w4a4")
            reg4 = importlib.import_module("tilescale.ppu.ep64.w4a4_reg4")
            d = w.d
            calls = []

            def record(name):
                return lambda *args: calls.append(name)

            def projection(down, bm, cap, rows, tiles, part=0, *, unroll_ring, wave=0, fold=False):
                expected_ring = 21 <= bound <= 48 or 65 <= bound <= (1536 if down else 512)
                self.assertEqual(unroll_ring, expected_ring, (down, bound))
                self.assertEqual((cap, rows, tiles), (1536, 590592, 18456))
                if wave:
                    self.assertEqual(fold, strategy == "fold" and down and wave == 1)
                    self.assertEqual((part, bm), (0, 128))
                    return record(("down" if down else "up", bm, wave))
                return record(("down" if down else "up", bm, part))

            def reg4_fc1(rows, tiles, part):
                self.assertEqual((rows, tiles), (590592, 18456))
                self.assertIn(bound, (512, 1024))
                return record(("reg4", 128, part))

            dev = torch.device("meta")

            def pair(n, k):
                weight = torch.empty((7, n, k // 2), dtype=torch.uint8, device=dev)
                scale = torch.empty((7, k // 64, n), dtype=torch.uint16, device=dev).transpose(1, 2)
                return weight, scale

            # Bind all compiler signatures even on hosts without a PPU SDK.
            def compiler(name, build):
                return create_autospec(getattr(d, name), side_effect=build)

            with (
                patch.multiple(
                    torch.cuda,
                    Stream=Mock(side_effect=lambda **kw: Mock()),
                    Event=Mock(side_effect=Mock),
                    current_stream=Mock(),
                    stream=lambda _: nullcontext(),
                ),
                patch.object(w, "compile_projection", projection),
                patch.object(reg4, "compile_reg4_fc1", reg4_fc1),
                patch.multiple(
                    d,
                    Mnnvl64SymmetricWindow=Mock(),
                    compile_ep64_disp_v4=compiler("compile_ep64_disp_v4", lambda **kw: record("disp")),
                    compile_ep64_disp_barrier_plan=compiler("compile_ep64_disp_barrier_plan", lambda *args, **kw: record("plan")),
                    compile_ep64_gath_worker=compiler("compile_ep64_gath_worker", lambda **kw: record(("gather", kw["part"]))),
                    compile_ep64_ret_barrier=compiler("compile_ep64_ret_barrier", lambda: record("barrier")),
                    compile_ep64_combine=compiler("compile_ep64_combine", lambda **kw: record("combine")),
                ),
            ):
                layer = w.TileScaleEp64W4A4MegaMoE(dev, 0, None, 1536)
                self.assertEqual(layer.ws.grouped_s.shape, (80, 590592))
                self.assertEqual(layer.ws.mid_q.shape, (590592, 1152))
                self.assertEqual(layer.ws.mid_s.shape, (36, 590592))
                self.assertFalse(hasattr(layer.ws, "mid_bf16"))
                for t, bound, bm in (
                    (0, 512, 128),
                    (16, 16, 32),
                    (20, 20, 32),
                    (21, 21, 64),
                    (32, 32, 64),
                    (48, 48, 64),
                    (49, 49, 128),
                    (64, 64, 128),
                    (8, 65, 128),
                    (128, 128, 128),
                    (256, 256, 128),
                    (512, 512, 128),
                    (32, 513, 128),
                    (1024, 1024, 128),
                    (1536, 1536, 128),
                ):
                    calls.clear()
                    x = torch.empty((t, 5120), dtype=torch.bfloat16, device=dev)
                    ids = torch.empty((t, 6), dtype=torch.int64, device=dev)
                    scores = torch.empty((t, 6), dtype=torch.float32, device=dev)
                    args = (x, ids, scores, *pair(4608, 5120), *pair(5120, 2304))
                    out = torch.empty_like(x)
                    self.assertIs(layer.forward_routed(*args, out=out, max_tokens_global=bound), out)
                    parts = [1, 2] if bound >= 256 else [0]
                    up = "reg4" if bound in (512, 1024) else "up"
                    expected = ["disp", "plan"] + [("gather", p) for p in parts] + [(up, bm, p) for p in parts]
                    self.assertEqual(calls, expected + [("down", bm, 0), "barrier", "combine"])

                    if t:
                        calls.clear()

                        def shared(inp):
                            calls.append("shared")
                            return torch.empty_like(inp)

                        with patch.object(torch.Tensor, "record_stream", lambda *_: None):
                            layer.forward_routed(*args, out=out, max_tokens_global=bound, shared_fn=shared)
                        expected = ["disp", "plan", ("gather", 0), (up, bm, 0), ("down", bm, 0), "barrier", "combine"]
                        expected.insert(1 if bound <= 20 else 3, "shared")
                        self.assertEqual(calls, expected)
                    for strategy in ("split", "overlap", "fold"):
                        for use_shared in (False, True) if t else (False,):
                            calls.clear()
                            ws = layer.ws
                            ws.gather_start.record.side_effect = record("fork")
                            ws.gather_stream.wait_event.side_effect = record("ready")
                            ws.gather_done.record.side_effect = record("drain")
                            torch.cuda.current_stream().wait_event.side_effect = lambda ev, ws=ws: calls.append(
                                "join" if ev is ws.gather_done else "shared_join"
                            )
                            with patch.object(torch.Tensor, "record_stream", lambda *_: None):
                                layer.forward_routed(
                                    *args,
                                    out=out,
                                    max_tokens_global=bound,
                                    shared_fn=shared if use_shared else None,
                                    projection_schedule=strategy,
                                )
                            seq = ["disp", "plan"]
                            if use_shared and bound <= 20:
                                seq.insert(1, "shared")
                            if bound >= 512:
                                seq.append(("gather", 0))
                                if use_shared:
                                    seq.append("shared")
                                seq.append(("up", bm, 1))
                                if strategy in ("overlap", "fold"):
                                    seq.extend(["fork", ("up", bm, 2), "ready", ("down", bm, 1), "drain", "join"])
                                else:
                                    seq.extend([("up", bm, 2), ("down", bm, 1)])
                                seq.append(("down", bm, 2))
                            elif not use_shared and bound >= 256:
                                seq.extend(
                                    [
                                        ("gather", 1),
                                        "fork",
                                        "ready",
                                        ("gather", 2),
                                        "drain",
                                        ("up", bm, 1),
                                        "join",
                                        ("up", bm, 2),
                                        ("down", bm, 0),
                                    ]
                                )
                            else:
                                seq.append(("gather", 0))
                                if use_shared and bound > 20:
                                    seq.append("shared")
                                seq.extend([("up", bm, 0), ("down", bm, 0)])
                            seq.append("barrier")
                            if use_shared:
                                seq.append("shared_join")
                            self.assertEqual(calls, seq + ["combine"], (bound, strategy, use_shared))
                            ws.gather_start.record.side_effect = ws.gather_stream.wait_event.side_effect = None
                            ws.gather_done.record.side_effect = torch.cuda.current_stream().wait_event.side_effect = None
                with self.assertRaises(ValueError):
                    layer.forward_routed(*args, projection_schedule="invalid")
                calls.clear()
                with self.assertRaises(ValueError):
                    layer.forward_routed(*args, max_tokens_global=512)
                self.assertEqual(calls, [])
                layer.close()
                with self.assertRaises(RuntimeError):
                    layer.forward_routed(*args)


if __name__ == "__main__":
    unittest.main()
