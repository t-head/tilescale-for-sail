"""CPU tests for the EP32 public contract and replicated placement."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe, pack_experts, select_schedule
from tilescale.ppu.megamoe.placement import expert_layout


class TestEP32(unittest.TestCase):
    def test_row12s_contract(self):
        cfg = MegaMoEConfig.qwen45(160, ep_size=32, row12s=True)
        self.assertFalse(MegaMoEConfig.qwen45(160, ep_size=32).ep32_row12s)
        self.assertEqual(select_schedule(cfg).blocks, 153)
        for capacity, world in ((159, 32), (161, 32), (512, 32), (160, 16)):
            with self.assertRaisesRegex(ValueError, "row12s"):
                MegaMoEConfig.qwen45(capacity, ep_size=world, row12s=True)
        with self.assertRaisesRegex(ValueError, "row12s"):
            MegaMoEConfig(32, 2560, 2560, 640, 10, 160, ep32_row12s=True)
        backend = SimpleNamespace(pack=Mock())
        with patch.dict(sys.modules, {"tilescale.ppu.megamoe.ep32": backend}):
            pack_experts(cfg, 1, 2, group="ep")
            backend.pack.assert_called_once_with(1, 2, group="ep", placement=None, row12s=True)

    def test_paired_scale_planes(self):
        import torch

        from tilescale.ppu.megamoe.ep32_scales import pack_scales

        def scales(lo, cols):
            # Different low and high nibbles in each byte expose swapped K64 planes.
            raw = torch.arange(2 * 40 * cols * 2).reshape(2, 40, cols * 2)
            raw = (raw + 3 * torch.arange(40)[None, :, None]) % 16 + lo
            return raw.to(torch.uint8).view(torch.uint16)

        up, down = scales(0, 16), scales(240, 8)
        a, b, origins = pack_scales(up, down)
        self.assertEqual(origins, 240 << 8)
        for packed, original, origin in [(a, up, 0), (b, down, 240)]:
            self.assertEqual(packed.size(1), 20)
            codes = packed.view(torch.uint8)
            decoded = torch.stack([codes & 15, codes >> 4], dim=2).flatten(1, 2) + origin
            self.assertTrue(torch.equal(decoded, original.view(torch.uint8)))

        up.view(torch.uint8)[0, 0, 0] = 16
        a, b, origins = pack_scales(up, down)
        self.assertIs(a, up)
        self.assertEqual(b.size(1), 20)
        self.assertEqual(origins, 240 << 8)
        down.view(torch.uint8)[0, 0, 0] = 239
        a, b, origins = pack_scales(up, down)
        self.assertIs(a, up)
        self.assertIs(b, down)
        self.assertEqual(origins, 0)

    def test_schedule(self):
        for capacity in (1, 37, 160, 512):
            cfg = MegaMoEConfig.qwen45(capacity, ep_size=32)
            self.assertEqual((cfg.local_experts, cfg.num_experts), (24, 640))
            self.assertGreaterEqual(cfg.max_rows, 32 * capacity * 10 + 24 * 63)
            self.assertEqual(select_schedule(cfg).blocks, 153)
        self.assertEqual(select_schedule(MegaMoEConfig.qwen45()).blocks, 117)
        for capacity, world in ((513, 32), (0, 32), (160, 8)):
            with self.assertRaises(ValueError):
                MegaMoEConfig.qwen45(capacity, ep_size=world)

    def test_default_and_replicas(self):
        for rank in range(32):
            targets, lut = expert_layout(None, rank)
            self.assertEqual(targets, list(range(rank, 640, 32)) + [0] * 4)
            self.assertEqual(lut, list(range(640)))
        slots = list(reversed(range(640))) + list(range(64)) + [-1] * 64
        layouts = [expert_layout(slots, r) for r in range(32)]
        for _, lut in layouts:
            for expert, slot in enumerate(lut):
                self.assertEqual(slots[slot], expert)
                self.assertEqual(layouts[slot % 32][0][slot // 32], expert)
        self.assertEqual(sum(lut[0] == 640 for _, lut in layouts), 16)

    def test_bad_layout(self):
        for slots in ([0], [0, 0], [-2, 1], [0, 2], [True, 0]):
            with self.assertRaises(ValueError):
                expert_layout(slots, 0, world=2, experts=2, slots_per_rank=1)

    def test_binding(self):
        cfg = MegaMoEConfig.qwen45(160, ep_size=32)
        backend = SimpleNamespace(EP32Experts=Mock(), pack=Mock())
        with patch.dict(sys.modules, {"tilescale.ppu.megamoe.ep32": backend}):
            create_megamoe(cfg, group="ep")
            backend.EP32Experts.assert_called_once_with(cfg, "ep", None)
            pack_experts(cfg, 1, 2, group="ep", placement="row")
            backend.pack.assert_called_once_with(1, 2, group="ep", placement="row", row12s=False)
        with self.assertRaises(ValueError):
            pack_experts(MegaMoEConfig.qwen45(), 1, 2, placement="row")
