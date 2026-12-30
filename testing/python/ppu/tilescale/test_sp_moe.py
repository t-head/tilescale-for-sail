"""Contract and index tests; no accelerator or SP-MoE installation required."""

from dataclasses import replace
from pathlib import Path
import ast
import sys
import unittest

from tilescale.ppu.sp_moe import Shape, select_schedule


class SPContracts(unittest.TestCase):
    def setUp(self):
        self.ds = Shape(16, 384, 512, 6, 5120, 2304)

    def test_original_limits(self):
        for ep in (1, 2, 4, 8, 16, 32, 64):
            for topk in (1, 2, 6, 10, 16):
                s = Shape(ep, ep * 16, 768, topk, 8192, 128)
                self.assertEqual(s.local_experts, 16)
                self.assertGreaterEqual(s.rows, ep * 768 * topk + 63 * s.local_experts)
                self.assertEqual(s.rows % 64, 0)
        for field, invalid in (
            ("ep", 0),
            ("ep", 65),
            ("capacity", 0),
            ("capacity", True),
            ("hidden", 8193),
            ("hidden", 256),
            ("experts", 385),
            ("topk", 17),
            ("topk", 0),
            ("intermediate", 192),
            ("intermediate", 0),
        ):
            with self.assertRaises((ValueError, TypeError)):
                replace(self.ds, **{field: invalid})

    def test_dispatch(self):
        for t in (64, 160, 191):
            p = select_schedule(replace(self.ds, capacity=t), t)
            self.assertEqual((p.backend, p.fc2_lead), ("flash_hw", 22))
        self.assertEqual(select_schedule(self.ds, 160).backend, "flash_hw")
        for t in (0, 1, 63, 73, 128, 191, 192, 256, 512):
            self.assertEqual(select_schedule(self.ds, t).backend, "flash_wave")
        self.assertEqual(select_schedule(self.ds, 128).blocks, 153)
        self.assertEqual(select_schedule(self.ds, 192).blocks, 156)
        for formats in [(False, False), (True, False), (False, True)]:
            self.assertEqual(select_schedule(self.ds, 160, compact=formats).blocks, 117)
            self.assertEqual(select_schedule(self.ds, 160, compact=formats).backend, "flash_wave")
        for clamp in (None, 0, 2.5):
            self.assertEqual(select_schedule(self.ds, 160, activation_clamp=clamp).backend, "fabric")
        for clamp in (float("nan"), -1, True, float("inf"), 1.0e39):
            with self.assertRaises(ValueError):
                select_schedule(self.ds, 160, activation_clamp=clamp)
        for t in (-1, 513):
            with self.assertRaises(ValueError):
                select_schedule(self.ds, t)

    def test_shared_lead(self):
        for cap in (160, 256, 512):
            shape = replace(self.ds, capacity=cap)
            for ces in (1, 2, 3, 4):
                plan = select_schedule(shape, 160, shared=True, comm_ces=ces)
                self.assertEqual((plan.backend, plan.fc2_lead, plan.blocks), ("flash_hw", 14, 156))
                self.assertGreater(4 * (40 - 4 * ces), 40)
                self.assertEqual(select_schedule(shape, 160, comm_ces=ces).fc2_lead, 22)
            self.assertEqual(select_schedule(shape, 160, shared=True, comm_ces=5).fc2_lead, 22)
            self.assertEqual(select_schedule(shape, 160, shared=True, compact=(True, False)).backend, "flash_wave")
        self.assertEqual(select_schedule(replace(self.ds, capacity=128), 128, shared=True).fc2_lead, 22)

    def test_fp8_partition_and_credits(self):
        from tilescale.ppu.sp_moe.schedule import partitioned_fp8

        for capacity in (160, 161, 256, 512):
            shape = replace(self.ds, capacity=capacity)
            for ces in (1, 2, 3, 4):
                self.assertTrue(partitioned_fp8(shape, ces, "ZW-M890P"))
                # A full M64 tile has four 16-row or eight 8-row credits.
                # Every live row must be pulled once for every tail size.
                for threads, groups in ((512, 4), (128, 8)):
                    warps = threads // 32
                    for live in range(1, 65):
                        rows = [r for part in range(groups) for w in range(warps) for r in range(part * warps + w, live, warps * groups)]
                        self.assertEqual(sorted(rows), list(range(live)))
                        self.assertEqual((64 // groups) * groups, 64)
                # Allow a partial tile at every expert even under skew.
                self.assertGreaterEqual(shape.rows, shape.ep * shape.slots + 63 * shape.local_experts)
                self.assertEqual(shape.rows % 64, 0)
                self.assertGreaterEqual(4 * (40 - 4 * ces), 40)
            self.assertFalse(partitioned_fp8(shape, 5, "ZW-M890P"))
            self.assertFalse(partitioned_fp8(shape, 2, "OAM-810E"))
        for field, value in (
            ("capacity", 159),
            ("capacity", 513),
            ("topk", 5),
            ("ep", 8),
            ("experts", 256),
            ("intermediate", 2048),
            ("hidden", 4096),
        ):
            self.assertFalse(partitioned_fp8(replace(self.ds, **{field: value}), 2, "ZW-M890P"))

    def test_situ(self):
        shape = Shape(16, 640, 512, 10, 2560, 2560)

        def select(s, t, shared=False):
            return select_schedule(s, t, activation="situ", activation_clamp=None, compact=(False, False), shared=shared)

        self.assertEqual(shape.local_experts, 40)
        self.assertEqual(select(shape, 160).backend, "flash_hw")
        self.assertEqual(select(shape, 160, True).backend, "flash_hw")
        self.assertEqual(select(replace(shape, capacity=128), 128).backend, "flash_hw")
        for t in (0, 1, 159, 192, 512):
            self.assertEqual(select(shape, t).backend, "flash_wave")
        from tilescale.ppu.sp_moe.schedule import partitioned_fp8

        self.assertFalse(partitioned_fp8(shape, 2, "M890P"))
        for field, value in (("capacity", 513), ("topk", 8), ("hidden", 5120), ("experts", 384), ("ep", 8)):
            with self.assertRaises(ValueError):
                select(replace(shape, **{field: value}), 160)
        with self.assertRaises(ValueError):
            select_schedule(shape, 160, activation="situ", activation_clamp=10)

    def test_dynamic_height(self):
        shape = Shape(16, 128, 1024, 8, 1536, 384)
        for t, rows in [(0, 16), (12, 16), (13, 32), (24, 32), (25, 64), (1024, 64)]:
            plan = select_schedule(shape, t)
            self.assertEqual((plan.backend, plan.tile_rows), ("fabric", rows))
        self.assertNotEqual(select_schedule(shape, 32), select_schedule(replace(shape, experts=512), 32))

    def test_coverage(self):
        # Cover the dependent work queue including zero, partial and skewed inputs.
        for count in (0, 1, 7, 16, 63, 64, 191, 192, 513):
            for experts in (1, 3, 24, 128):
                s = Shape(16, experts * 16, 513, 1, 1024, 128)
                plan = select_schedule(s, count)
                height = plan.tile_rows
                for hist in [[count * 16] + [0] * (experts - 1), [count * 16 // experts] * experts]:
                    end = sum((v + height - 1) // height * height for v in hist)
                    self.assertLessEqual(end, s.rows)
                    self.assertLessEqual(end // height, s.max_tiles)

    def test_signatures(self):
        # Compare locally when the upstream checkout is supplied by the runner.
        import os

        if "SP_MOE_REFERENCE" not in os.environ:
            self.skipTest("Set SP_MOE_REFERENCE to the pinned upstream tree for signature checks")
        base = Path(os.environ["SP_MOE_REFERENCE"]) / "sp_moe"

        def functions(f):
            result = {}
            for v in ast.walk(ast.parse(f.read_text())):
                if not isinstance(v, ast.FunctionDef):
                    continue
                a = v.args
                if root in f.parents:
                    # The extra options must be keyword-only and preserve default behavior.
                    extra = {
                        "get_symm_buffer_for_fp4_sp_moe": ("expert_layout", "shared_shape"),
                        "__init__": ("expert_layout", "shared_shape"),
                        "fp4_fp4_sp_moe": ("shared_input", "shared_output"),
                    }.get(v.name)
                    if extra:
                        self.assertEqual(tuple(k.arg for k in a.kwonlyargs[-2:]), extra)
                        self.assertEqual(
                            [ast.literal_eval(n) for n in a.kw_defaults[-2:]],
                            [None, None] if extra[0] == "shared_input" else ["contiguous", None],
                        )
                        del a.kwonlyargs[-2:]
                        del a.kw_defaults[-2:]
                result[v.name] = ast.dump(a)
            return result

        root = Path(sys.modules["tilescale.ppu.sp_moe"].__file__).parent
        ours = functions(root / "api.py") | functions(root / "packing.py")
        for p, name in (
            ("apis", "fp4_fp4_sp_moe"),
            ("apis", "get_symm_buffer_for_fp4_sp_moe"),
            ("runtime", "__init__"),
            ("layout", "transform_weights_for_fp4_sp_moe"),
        ):
            self.assertEqual(ours[name], functions(base / p / "fp4_sp_moe.py")[name])
        for p, name in (
            ("apis", "fp8_fp4_sp_moe"),
            ("apis", "get_symm_buffer_for_sp_moe"),
            ("runtime", "__init__"),
            ("layout", "transform_weights_for_sp_moe"),
        ):
            self.assertEqual(ours[name], functions(base / p / "sp_moe.py")[name])


if __name__ == "__main__":
    unittest.main()
