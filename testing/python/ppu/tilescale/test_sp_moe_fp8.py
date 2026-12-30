"""CPU checks for SP-MoE FP8 packets. No PPU or original SP-MoE required."""

import unittest

import torch

from tilescale.ppu.sp_moe.packing import transform_weights_for_sp_moe as pack, validate


class TestPackets(unittest.TestCase):
    def setUp(self):
        self.one = (torch.zeros((1, 256, 512), dtype=torch.uint8), torch.full((1, 256, 32), 120, dtype=torch.uint8))
        self.two = (torch.zeros((1, 1024, 64), dtype=torch.uint8), torch.full((1, 1024, 4), 120, dtype=torch.uint8))

    def test_interleaved_shards(self):
        from tilescale.ppu.sp_moe.packing import interleave_plan

        ep, local = 16, 40
        plans = [interleave_plan(ep, r, local) for r in range(ep)]
        for dst, (_, _, recv) in enumerate(plans):
            ids = []
            for src, (order, send, _) in enumerate(plans):
                self.assertEqual(send[dst], recv[src])
                start = sum(send[:dst])
                ids.extend(src * local + i for i in order[start : start + send[dst]])
            self.assertEqual(ids, list(range(dst, ep * local, ep)))

    def test_per_projection(self):
        for small in (self.one, self.two):
            self.one[1].fill_(120)
            self.two[1].fill_(120)
            wide = self.two if small is self.one else self.one
            small[1][0, 0, 0] = 123
            wide[1][0, 0, 0] = 124
            w1, w2 = pack(self.one, self.two)
            self.assertEqual((w1[0].ndim, w2[0].ndim), (2, 3) if small is self.one else (3, 2))
            validate(w1, 256, 1024, torch.device("cpu"), 1)
            validate(w2, 1024, 128, torch.device("cpu"), 1)
            with self.assertRaises(ValueError):
                validate((w1[0], float("nan")), 256, 1024, torch.device("cpu"), 1)

    def test_rebase(self):
        for low, high, factor in ((1, 27, 2.0**-113), (228, 254, 2.0**114), (114, 140, 1.0)):
            self.one[1].fill_(low)
            self.one[1][0, 0, 0] = high
            a, b = pack(self.one, self.two)
            self.assertEqual(a[1], factor)
            self.assertEqual(b[1], 1.0)
            self.assertEqual(int(a[0][0, 0, 4096]), 140)
        for low, high in ((0, 1), (229, 255), (117, 144)):
            self.two[1].fill_(low)
            self.two[1][0, 0, 0] = high
            with self.assertRaisesRegex(ValueError, "E8M0"):
                pack(self.one, self.two)

    def test_packet_order(self):
        # Distinct gate/up panels and independent paired stripe origins.
        for col in range(256):
            self.one[0][0, col].fill_(col)
            self.one[1][0, col].fill_(118 + (col % 128) // 64 * 4 + col % 4)
        data = pack(self.one, self.two)[0][0][0]
        self.assertEqual(data[-128:-120].tolist(), [118] * 4 + [122] * 4)
        self.assertFalse(data[-120:].any())
        self.assertEqual([int(data[i * 512]) for i in range(8)], [0, 16, 128, 144, 32, 48, 160, 176])
        self.assertEqual(int(data[4096]), 0b10001000)
        self.assertEqual(int(data[4096 + 16]), 0b11011101)

    def test_shared_layout(self):
        pairs = [
            (torch.arange(n, dtype=torch.int32).byte()[:, None].expand(n, k).contiguous().view(torch.float8_e4m3fn), torch.ones(n, 1))
            for n, k in ((256, 1024), (1024, 128))
        ]
        first, second = pack(*pairs)
        self.assertEqual(first[0].shape, (2, 16, 8192))
        self.assertEqual(second[0].shape, (8, 2, 8192))
        self.assertEqual([int(first[0][0, 0, i * 512]) for i in range(4)], [0, 16, 128, 144])
        self.assertIs(second[1], pairs[1][1])
        with self.assertRaises(ValueError):
            pack(pairs[0], self.two)


if __name__ == "__main__":
    unittest.main()
