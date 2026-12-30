"""Offline CPU tests for tilescale.ppu.megamoe.optimized_decode (no GPU, no compile, no driver)."""

import ctypes
import importlib.util
import unittest

import torch
import torch.distributed as dist

from tilescale.ppu.megamoe.optimized_decode import build, runtime, weights as W

CONFIGS = [(ep, c) for ep in (4, 8) for c in build.BUCKETS]
GEN = torch.Generator().manual_seed(0)


def _scale(E, N, Kb, base):
    raw = torch.randint(0, 4, (E * N * Kb // 16,), generator=GEN, dtype=torch.uint8) + base
    raw[0] = base
    return raw, raw.view(torch.uint16).reshape(E, Kb // 32, N)


class LayoutTable(unittest.TestCase):
    def test_sixteen_configs(self):
        self.assertEqual(sorted(W.LAYOUTS), CONFIGS)
        self.assertEqual((tuple(runtime.SUPPORTED_EP), runtime.SUPPORTED_CAPACITY), ((4, 8), build.BUCKETS))
        for (ep, c), lay in W.LAYOUTS.items():
            with self.subTest(ep=ep, capacity=c):
                self.assertIsInstance(lay, W.Layout)
                if lay.placement is not None:
                    self.assertEqual((runtime.TOTAL_EXPERTS // ep) % lay.placement.block, 0)
        for bad in ({"atom": "x"}, {"span": 4}, {"inline": True}, {"tiles": True, "strips": True, "inline": True}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                W.Layout(**bad)

    def test_static_placement_is_bijection(self):
        for (ep, c), lay in W.LAYOUTS.items():
            if lay.placement is None:
                continue
            with self.subTest(ep=ep, capacity=c):
                E = runtime.TOTAL_EXPERTS // ep
                idx = [W._placement_index(E, ep, r, lay.placement, "cpu") for r in range(ep)]
                self.assertTrue(all(i.numel() == E for i in idx))
                self.assertTrue(torch.equal(torch.cat(idx).sort().values, torch.arange(runtime.TOTAL_EXPERTS)))
        with self.assertRaises(ValueError):
            W._placement_index(3, 4, 0, W.Placement(2, 1), "cpu")


class PrepareWeights(unittest.TestCase):
    def test_two_bit_scale_roundtrip(self):
        E, N, Kb, base = 2, 256, 128, 118
        w = torch.randint(0, 256, (E, N, Kb), generator=GEN, dtype=torch.uint8)
        raw, s = _scale(E, N, Kb, base)
        ((cw, cs),) = W.prepare_weights([(w, s)], 4, 32, 0, "cpu")
        self.assertTrue(torch.equal(cw, w))
        self.assertEqual((cs.shape, cs.dtype, cs.stride()), ((E, N, Kb // 32), torch.uint16, (N * Kb // 32, 1, N)))
        buf, payload = cs.transpose(1, 2).contiguous().view(torch.uint8).flatten(), E * N * Kb // 64
        self.assertTrue(bool((buf[:4] == base).all()) and not buf[4:128].any() and not buf[128 + payload :].any())
        digits = torch.stack([(buf[128 : 128 + payload] >> (2 * i)) & 3 for i in range(4)], 1) + base
        want = raw.reshape(E, Kb // 32, N // 256, 256, 2).permute(0, 2, 1, 3, 4).reshape(-1, 4)
        self.assertTrue(torch.equal(digits, want))

    def test_inline_panel_groups_share_one_allocation(self):
        E, N, Kb = 1, 512, 512
        w = torch.randint(0, 256, (E, N, Kb), generator=GEN, dtype=torch.uint8)
        ((c, s),) = W.prepare_weights([(w, _scale(E, N, Kb, 7)[1])], 8, 32, 0, "cpu")
        self.assertEqual(c.untyped_storage().data_ptr(), s.untyped_storage().data_ptr())
        self.assertEqual((s.shape, c.untyped_storage().nbytes()), ((E, N, Kb // 32), w.numel() + E * N * Kb // 16))
        flat, tile = c.reshape(-1), 128 * 128
        self.assertTrue(torch.equal(flat[:tile].view(128, 128), w[0, :128, :128]))
        self.assertTrue(torch.equal(flat[tile + 256 : 2 * tile + 256].view(128, 128), w[0, 128:256, :128]))

    def test_out_of_range_fails(self):
        w = torch.zeros(1, 256, 128, dtype=torch.uint8)
        raw, s = _scale(1, 256, 128, 120)
        for args in ((4, 3, 0), (2, 1, 0), (4, 32, -1), (4, 32, 4), (8, 32, 8)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                W.prepare_weights([(w, s)], *args, "cpu")
        for bad in ([], [(w[:, :128], s)], [(w[..., :16], s)], [(w, s[:, :2])]):
            with self.assertRaises(ValueError):
                W.prepare_weights(bad, 4, 32, 0, "cpu")
        if not (dist.is_available() and dist.is_initialized()):
            with self.assertRaises(RuntimeError):
                W.prepare_weights([(w, s)], 8, 1, 0, "cpu")
        raw[7] = 124
        with self.assertRaisesRegex(ValueError, "2-bit"):
            W.prepare_weights([(w, s)], 4, 32, 0, "cpu")

    @unittest.skipUnless(importlib.util.find_spec("fcntl"), "load_library is POSIX-only")
    def test_build_rejects_unsupported_before_compiling(self):
        for ep, c in ((2, 1), (4, 3), (8, 256)):
            with self.subTest(ep=ep, capacity=c), self.assertRaises(ValueError):
                build.load_library(ep, c)


class RuntimeAbi(unittest.TestCase):
    def test_inline_peers_bytes(self):
        A, B = runtime._Args, runtime._ArgsWithInlinePeers
        names = [n for n, _ in A._fields_]
        self.assertEqual([n for n, _ in B._fields_], names + ["inline_peers"])
        self.assertTrue(all(getattr(A, n).offset == getattr(B, n).offset for n in names))
        self.assertEqual((B.inline_peers.offset, B.inline_peers.size), (ctypes.sizeof(A), 64))
        if ctypes.sizeof(ctypes.c_void_p) == 8:
            self.assertEqual((ctypes.sizeof(A), ctypes.sizeof(B)), (232, 296))
        args = B()
        args.inline_peers[7] = 2**64 - 1
        off = B.inline_peers.offset
        self.assertEqual(bytes(args)[off + 56 : off + 64], b"\xff" * 8)
        self.assertFalse(any(bytes(args)[off : off + 56]))
        with self.assertRaises(IndexError):
            args.inline_peers[8] = 1
        self.assertEqual([k for k in CONFIGS if runtime._uses_inline_peers(*k)], [(8, 8)])

    def test_row_height_and_ipc_bounds(self):
        heights = [runtime._row_height(e, c) for e in (4, 8) for c in (8, 16, 64, 128)]
        self.assertEqual(heights, [8, 12, 14, 32, 8, 12, 24, 32])
        for ep, c in CONFIGS:
            with self.subTest(ep=ep, capacity=c):
                h = runtime._row_height(ep, c)
                slots, experts = ep * c * runtime.TOP, runtime.TOTAL_EXPERTS // ep
                first = min(experts, slots)
                self.assertLessEqual(h, 16 if h <= 16 else 32)
                self.assertGreaterEqual((first + (slots - first) // h) * h, slots)
                factor = runtime._packet_factor(ep, c)
                packet = 2 * ep * (runtime.HIDDEN // 128) * 8 + c * runtime.HIDDEN * factor
                dma = c * runtime.PACKET_WORDS * 4
                recv = ep * dma * (2 if factor in (30, 40) else 1)
                size = packet + runtime.EPOCH_BYTES + recv
                self.assertEqual(((packet + runtime.EPOCH_BYTES) % 16, dma % 16), (0, 0))
                self.assertLessEqual(packet + runtime.EPOCH_BYTES + ep * dma, size)
                self.assertLess(size, 2**31)


if __name__ == "__main__":
    unittest.main()
