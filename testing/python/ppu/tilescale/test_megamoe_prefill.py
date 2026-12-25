"""EP8 prefill policy and lifecycle tests. No SDK or accelerator required."""

from dataclasses import replace
from importlib import import_module
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe, select_schedule


class TestPrefill(unittest.TestCase):
    def test_bucket_and_projection_pair(self):
        for low, high, tile, name in [
            (0, 140, 32, "prefill"),
            (141, 280, 64, "prefill"),
            (281, 1120, 256, "prefill"),
            (1121, 4096, 256, "prefill_packed"),
            (4097, 8192, 256, "prefill_packed"),
            (8193, 32768, 256, "prefill_cross"),
        ]:
            for t in (low, high):
                cfg = MegaMoEConfig.rsinfer_prefill(t)
                self.assertEqual(cfg.capacity, high)
                schedule = select_schedule(cfg, "prefill")
                self.assertTrue(schedule.is_prefill)
                self.assertEqual((schedule.backend, schedule.tile_rows), (name, tile))
                compatible = select_schedule(cfg, "prefill_compat")
                self.assertTrue(compatible.is_prefill)
                self.assertEqual((compatible.backend, compatible.tile_rows), ("prefill", tile))
                if high > 4096:
                    self.assertEqual(select_schedule(cfg), schedule)
                    for profile in ("staged", "pipeline", "dma", "m32"):
                        with self.assertRaises(ValueError):
                            select_schedule(cfg, profile)
                else:
                    self.assertFalse(select_schedule(cfg).is_prefill)
        for t in (-1, True, 0.5, 32769):
            with self.assertRaises(ValueError):
                MegaMoEConfig.rsinfer_prefill(t)

    def test_reject_incompatible_abi(self):
        with self.assertRaises(ValueError):
            select_schedule(MegaMoEConfig.rsinfer(64), "prefill_compat")
        for change in (
            dict(ep_size=16),
            dict(hidden=4096),
            dict(intermediate=1024),
            dict(num_experts=512),
            dict(top_k=4),
            dict(activation_clamp=0),
        ):
            with self.subTest(change=change):
                cfg = replace(MegaMoEConfig.rsinfer(4096), **change)
                self.assertEqual(select_schedule(cfg).backend, "staged")
                with self.assertRaises(ValueError):
                    select_schedule(cfg, "prefill")
                with self.assertRaises(ValueError):
                    replace(cfg, capacity=32768)
        for n in (4, 64, 256, 2048):
            with self.assertRaises(ValueError):
                select_schedule(MegaMoEConfig.rsinfer(n), "prefill")
            with self.assertRaises(ValueError):
                create_megamoe(MegaMoEConfig.rsinfer(n), workspace=object())

    def test_workspace_lifetime_and_rank_agreement(self):
        torch, dg, group = Mock(), Mock(), Mock()
        group.size.return_value, group.rank.return_value = 8, 0
        device = SimpleNamespace(type="cuda", index=0)
        torch.device.return_value = device
        torch.cuda.current_device.return_value = 0
        torch.cuda.is_current_stream_capturing.return_value = False
        dg.get_num_sms.return_value = 39
        buf = dg.get_symm_buffer_for_mega_moe.return_value
        buf.group, buf.mma_type, buf.num_topk = group, "fp4xfp4", 6
        buf.intermediate_hidden, buf.staging_config = 2304, (416, 32768, 5120)
        buf.buffer.device, buf.buffer.nbytes = device, 512
        buf.buffer.data_ptr.return_value = 4096
        buf.handle.buffer_ptrs = list(range(4096, 4104))
        for i, view in enumerate((buf.x, buf.topk_idx, buf.topk_weights, buf.l2_acts, buf.l2_acts_sf)):
            view.data_ptr.return_value = 4096 + i
        cfg = MegaMoEConfig.rsinfer(32768)
        name = "tilescale.ppu.megamoe.prefill"
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": torch.distributed, "deep_gemm": dg, name + ".publish": Mock()}):
            pf = import_module(name)
            from pathlib import Path

            flags = pf.build.compiler_flags
            native = flags(Path("hgcc"))
            wrapper = flags(Path("nvcc"))
            self.assertIn("-arch=ppu_15", native)
            self.assertNotIn("-arch=sm_89", native)
            self.assertIn("-arch=sm_89", wrapper)
            self.assertEqual(wrapper[wrapper.index("-x") + 1], "cu")
            self.assertIn("-D__ppu_bfloat16=__nv_bfloat16", wrapper)
            with (
                patch.object(pf, "compile_stage", return_value=(Mock(), 1, (512, 0, 1, 2, 3, 4))),
                patch.object(pf.ctypes, "CDLL", return_value=Mock()),
            ):

                def gather(result, value, group):
                    result[:] = [value] * 8

                torch.distributed.all_gather_object.side_effect = gather
                plan = create_megamoe(cfg, group=group, workspace=buf)
                plan.close()
                buf.destroy.assert_not_called()
                with self.assertRaises(RuntimeError):
                    plan(*([None] * 7))
                owned = create_megamoe(cfg, group=group)
                owned.close()
                owned.close()
                buf.destroy.assert_called_once()
                buf.buffer.nbytes = 1024
                with self.assertRaises(ValueError):
                    create_megamoe(cfg, group=group, workspace=buf)
                buf.destroy.assert_called_once()
                torch.distributed.all_gather_object.side_effect = lambda result, value, group: result.__setitem__(0, value)
                with self.assertRaisesRegex(ValueError, "All ranks"):
                    create_megamoe(cfg, group=group, workspace=buf)


if __name__ == "__main__":
    unittest.main()
