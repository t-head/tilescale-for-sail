"""CPU tests for the EP32 public contract and replicated placement."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe, pack_experts, select_schedule
from tilescale.ppu.megamoe.placement import expert_layout


class TestEP32(unittest.TestCase):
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
            backend.pack.assert_called_once_with(1, 2, group="ep", placement="row")
        with self.assertRaises(ValueError):
            pack_experts(MegaMoEConfig.qwen45(), 1, 2, placement="row")
