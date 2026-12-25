"""Offline checks for the public MegaMoE API. Run with PYTHONPATH=."""

from dataclasses import replace
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from tilescale.ppu.megamoe import (
    MegaMoEConfig,
    create_megamoe,
    mega_moe,
    pack_experts,
    select_schedule,
)
from tilescale.ppu.megamoe.contract import validate_experts


class TestRoutedAPI(unittest.TestCase):
    def test_qwen45_specialization(self):
        for cap in (1, 4, 32, 160, 256, 512):
            cfg = MegaMoEConfig.qwen45(cap)
            schedule = select_schedule(cfg)
            self.assertEqual((schedule.backend, schedule.blocks, schedule.tile_rows), ("qwen45", 117, 64))
            self.assertEqual(select_schedule(cfg, "qwen45"), schedule)
            self.assertEqual(cfg.local_experts, 40)
            self.assertGreaterEqual(cfg.max_rows, 16 * cap * 10 + 40 * 63)
        # Shape alone must never select SiTU or change expert ownership.
        generic = MegaMoEConfig(16, 2560, 2560, 640, 10, 512)
        self.assertEqual(select_schedule(generic).backend, "staged")
        for field, value in [
            ("capacity", 513),
            ("capacity", 0),
            ("top_k", 6),
            ("ep_size", 8),
            ("activation_clamp", 10.0),
            ("hidden", 5120),
            ("activation", "other"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(cfg, **{field: value})
        for profile in ("general", "staged", "prefill", "m16"):
            with self.assertRaises(ValueError):
                select_schedule(cfg, profile)

    def test_collective_binding_and_call(self):
        backend, pack = Mock(), Mock()
        cfg = MegaMoEConfig.qwen45(160)
        with patch.dict(
            sys.modules,
            {
                "tilescale.ppu.ep16.qwen45": SimpleNamespace(
                    Qwen45Experts=backend,
                    pack=pack,
                )
            },
        ):
            plan = create_megamoe(cfg, group="ep", device="d")
            backend.assert_called_once_with(cfg, "ep", "d")
            pack_experts(cfg, "raw1", "raw2", group="ep")
            pack.assert_called_once_with("raw1", "raw2", group="ep")
        y = mega_moe("out", "l1", "l2", plan, x="x", topk_idx="ids", topk_weights="scores", shared_input="sx")
        plan.assert_called_once_with("x", "ids", "scores", "l1", "l2", None, "out", shared_input="sx")
        self.assertIs(y, plan.return_value)

    def test_checkpoint_to_mxfp4(self):
        for h, i in ((128, 64), (256, 192)):
            cfg = MegaMoEConfig(2, h, i, 4, 2, 4)

            def pair(n, k):
                return (
                    torch.randint(256, (2, n, k // 2), dtype=torch.uint8),
                    torch.randint(256, (2, n, k // 32), dtype=torch.uint8),
                )

            a, b = pair(2 * i, h), pair(h, i)
            l1, l2 = pack_experts(cfg, a, b)
            validate_experts(cfg, torch.device("cpu"), l1, l2, None, aligned=False)
            order = torch.arange(2 * i).reshape(2, i).T.flatten()
            self.assertTrue(torch.equal(l1[0], a[0][:, order]))
            self.assertTrue(torch.equal(l2[0], b[0]))
            for word, raw in ((l1[1], a[1][:, order]), (l2[1], b[1])):
                self.assertTrue(torch.equal(word.int() & 255, raw[..., 0::2]))
                self.assertTrue(torch.equal(word.int() >> 8, raw[..., 1::2]))
            with self.assertRaises(ValueError):
                pack_experts(cfg, l1, l2)

    def test_ep64_entry_points(self):
        import tilescale.ppu.ep64 as ep64

        language = SimpleNamespace(language=object())
        modules = {"tilelang": SimpleNamespace(ppu=language), "tilelang.ppu": language}
        with patch.dict(sys.modules, modules), patch.dict(vars(ep64)):
            from tilescale.ppu.ep64.ep64_moe import TileScaleEp64W4A8MegaMoE
            from tilescale.ppu.ep64.w4a4 import TileScaleEp64W4A4MegaMoE

            for bits, cls in ((4, TileScaleEp64W4A4MegaMoE), (8, TileScaleEp64W4A8MegaMoE)):
                cfg = MegaMoEConfig.rsinfer_ep64(activation_bits=bits)
                l1, l2 = self.packed_ep64(cfg)
                plan = cls.__new__(cls)
                plan._decode_ws = SimpleNamespace(e_local=7)
                plan.topk = 6
                x = torch.empty((16, 5120), dtype=torch.bfloat16, device="meta")
                out = torch.empty_like(x)
                ids = torch.empty((16, 6), dtype=torch.int64, device="meta")
                scores = torch.empty_like(ids, dtype=torch.float32)
                plan._empty_x = x
                plan.forward_routed = Mock(return_value=out)
                y = mega_moe(out, l1, l2, plan, x=x, topk_idx=ids, topk_weights=scores, max_tokens_global=32)
                self.assertIs(y, out)
                plan.forward_routed.assert_called_once_with(x, ids, scores, *l1, *l2, taken=None, out=out, max_tokens_global=32)
                with self.assertRaises(ValueError):
                    mega_moe(out, l1[:1], l2, plan, x=x, topk_idx=ids, topk_weights=scores)

    @staticmethod
    def packed_ep64(cfg):
        def pair(n, k):
            return tuple(torch.empty((7, n, k // d), dtype=torch.uint8, device="meta") for d in (2, 32))

        return pack_experts(cfg, pair(4608, 5120), pair(5120, 2304))

    def test_v5_shapes(self):
        l1, l2 = self.packed_ep64(MegaMoEConfig.rsinfer_ep64())
        for (w, scale, inv), n, k in ((l1, 4608, 5120), (l2, 5120, 2304)):
            self.assertEqual(w.shape, (7 * n * k // 256, 128))
            self.assertEqual(scale.shape, (7, n // 256, k // 128, 8, 8, 4))
            self.assertEqual((w.dtype, scale.dtype, inv), (torch.uint8, torch.uint32, 0.0625))


if __name__ == "__main__":
    unittest.main()
