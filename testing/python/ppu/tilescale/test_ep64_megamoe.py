"""EP64 factory, placement and scheduling checks without the SDK or a device."""

from collections import Counter
from dataclasses import replace
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tilescale.ppu.ep64 import balanced_order, e448_policy, ep64_initial_order, philox_policy, select_ep64_regime
from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe, select_schedule


class TestEP64(unittest.TestCase):
    def test_factory_contract(self):
        cfg = MegaMoEConfig.rsinfer_ep64()
        self.assertEqual(cfg.kernel_dims, (64, 512, 5120, 2304, 7, 6))
        self.assertEqual(select_schedule(cfg).backend, "ep64")
        self.assertEqual(select_schedule(cfg, "ep64"), select_schedule(cfg))
        for profile in ("tiny", "dma", "staged", "balanced"):
            with self.assertRaises(ValueError):
                select_schedule(cfg, profile)
        for delta in (
            dict(capacity=15),
            dict(capacity=513),
            dict(num_experts=384),
            dict(top_k=4),
            dict(hidden=4096),
            dict(intermediate=1024),
            dict(activation_clamp=None),
            dict(mode="full"),
        ):
            with self.assertRaises(ValueError):
                replace(cfg, **delta)

    def test_collective_init(self):
        cfg = MegaMoEConfig.rsinfer_ep64()
        group = object()
        dist = Mock()
        runtime = Mock()
        modules = {
            "torch": SimpleNamespace(distributed=dist),
            "torch.distributed": dist,
            "tilescale.ppu.ep64.ep64_moe": SimpleNamespace(TileScaleEp64W4A8MegaMoE=runtime),
        }
        with patch.dict(sys.modules, modules):
            for ready, size, rank in ((False, 64, 0), (True, 8, 0), (True, 64, -1)):
                dist.is_initialized.return_value = ready
                dist.get_world_size.return_value = size
                dist.get_rank.return_value = rank
                with self.assertRaises(ValueError):
                    create_megamoe(cfg, group=group, device="cuda:3")
            runtime.assert_not_called()
            dist.get_rank.return_value = 11
            self.assertIs(create_megamoe(cfg, group=group, device="cuda:3"), runtime.return_value)
            runtime.assert_called_once_with(
                "cuda:3",
                ep_rank=11,
                ep_group=group,
                experts_per_rank=7,
                topk=6,
                decode_max_tokens=512,
            )

            cfg = MegaMoEConfig.rsinfer_ep64(1280, philox=True)
            create_megamoe(cfg, group=group, device="cuda:3")
            runtime.assert_called_with(
                "cuda:3",
                ep_rank=11,
                ep_group=group,
                experts_per_rank=7,
                topk=6,
                decode_max_tokens=1280,
                philox=True,
            )

    def test_philox_verify(self):
        for kwargs in (dict(capacity=1281), dict(activation_bits=4), dict(philox=1)):
            with self.assertRaises(ValueError):
                MegaMoEConfig.rsinfer_ep64(**{"philox": True, **kwargs})
        with self.assertRaises(ValueError):
            replace(MegaMoEConfig.rsinfer(64), ep64_philox=True)
        for t in (16, 33, 255, 257, 513, 1023, 1280):
            self.assertEqual(philox_policy(t), select_ep64_regime(t, uniform_batch=True, e_local=7))
        for t, bm in ((32, 48), (64, 80), (128, 160), (256, 128), (512, 176), (1024, 176)):
            plan = philox_policy(t)
            self.assertEqual((plan.big_bm, plan.tail_bm), (bm, bm))
            self.assertFalse(plan.fc1_tile_limit)
            if t < 256:
                self.assertEqual(plan.fc2_big_bm, bm)
            if t == 256:
                self.assertEqual(plan.fc1_flags(tail=False, swiglu_limit=10), (True, True, True))
                self.assertEqual((plan.short_m, plan.fc2_short_rows), (96, 96))
                self.assertEqual(plan.gather_head, 0)
                self.assertFalse(plan.fc1_flags(tail=False, swiglu_limit=0.0)[1])
            if plan.route_amax:
                self.assertEqual(plan.dispatch_mode, "pull")
                self.assertFalse(plan.disp_lowt)
            if t >= 512:
                self.assertEqual(plan.gather_head, 4 if t == 1024 else 8)
                self.assertEqual((plan.fc2_big_bm, plan.fc2_short_rows), (160, 32) if t == 512 else (144, 64))
                self.assertTrue(plan.fc1_prefetch)
                self.assertFalse(plan.fc1_flags(tail=False, swiglu_limit=0.0)[1])

    def test_replica_placement(self):
        histogram = list(range(384))
        for order, hot in ((ep64_initial_order(), range(64)), (balanced_order(histogram), range(320, 384))):
            self.assertEqual(len(order), 448)
            self.assertEqual(Counter(order), Counter(range(384)) + Counter(hot))
            for expert in hot:
                hosts = {i // (8 * 7) for i, e in enumerate(order) if e == expert}
                self.assertEqual(len(hosts), 2)
        for invalid in ([0] * 384, [1] * 383, [1] * 383 + [-1], [1] * 383 + [True]):
            with self.assertRaises(ValueError):
                balanced_order(invalid)

    def test_pipeline_scope(self):
        for t in (8, 16, 32, 64, 128, 256, 512):
            for uniform in (False, True):
                plan = e448_policy(t, uniform_batch=uniform)
                active = t == 512 and not uniform
                self.assertEqual((plan.fc1_prefetch, plan.fc2_stream, plan.mid_stream), (active,) * 3)
                if not uniform and not active:
                    self.assertEqual(plan, select_ep64_regime(t, uniform_batch=False, e_local=7, topk=6))
        plan = e448_policy(512, uniform_batch=False)
        self.assertEqual((plan.big_bm, plan.tail_bm, plan.fc1_tile_limit, plan.gather_head), (176, 160, 21, 8))
        uniform = e448_policy(512, uniform_batch=True)
        self.assertEqual((uniform.big_bm, uniform.tail_bm), (128, 128))


if __name__ == "__main__":
    unittest.main()
