"""Local FC1 packed activation and FC2 return-layout regressions."""

import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available() and "M890" in torch.cuda.get_device_name(), "requires a ZW-M890P")
class TestW4A4Return(unittest.TestCase):
    def test_fc1_reused_panel(self):
        """Compare the physical bytes and scales across the two FC1 layouts."""
        from tilescale.ppu.ep64 import ep64_decode as d
        from tilescale.ppu.ep64.w4a4 import compile_projection

        with torch.device("cuda"):
            rows, live = 128, 121
            g = torch.Generator(device="cuda").manual_seed(1234)
            a = torch.randint(-128, 128, (rows, d.H // 2), dtype=torch.int8, generator=g)
            w = torch.randint(-128, 128, (14 * d.I, d.H // 2), dtype=torch.int8, generator=g)
            sa = torch.full((d.H // 64, rows), 0x7B7A, dtype=torch.uint16)
            sw = torch.full((7 * d.H // 64, 2 * d.I), 0x797B, dtype=torch.uint16)
            hits = torch.zeros(rows, dtype=torch.uint32)
            peers = torch.zeros(d.R, dtype=torch.int64)

            def project(bm, reg4=False):
                q = torch.full((rows, d.I // 2), 0xAA, dtype=torch.uint8)
                scale = torch.zeros((d.I // 64, rows), dtype=torch.uint16)
                queue = torch.zeros((32, 3), dtype=torch.int32)
                state = torch.zeros(d.ST_TOTAL, dtype=torch.int32)
                state[d.ST_SLOT1 + d.C_N_BIG] = rows // bm
                for tile in range(rows // bm):
                    queue[tile, 0] = 3
                    queue[tile, 1] = tile * bm
                    queue[tile, 2] = min(bm, live - tile * bm)
                if reg4:
                    from tilescale.ppu.ep64.w4a4_reg4 import compile_reg4_fc1

                    fn = compile_reg4_fc1(rows, 32)
                else:
                    fn = compile_projection(False, bm, rows, rows, 32)
                fn(a, sa, w, sw, q, scale, hits, queue, peers, state, 0)
                self.assertTrue((q[live:] == 0xAA).all().item())
                self.assertTrue((scale[:, live:] == 0).all().item())
                self.assertTrue((scale[:, :live] != 0).all().item())
                return q, scale

            expected = project(64)
            for reg4 in (False, True):
                with self.subTest(reg4=reg4):
                    actual = project(128, reg4)
                    for x, y in zip(actual, expected):
                        self.assertTrue(torch.equal(x, y))

    def test_column_order(self):
        from tilescale.ppu.ep64 import ep64_decode as d
        from tilescale.ppu.ep64.w4a4 import compile_projection

        with torch.device("cuda"):
            h, k, cap, rows, live = d.H, d.I, 128, 128, 13
            _, _, _, _, out, _, stride, size = d._ep64_sym_layout(cap, 6, 8, True)
            buf = torch.zeros(size, dtype=torch.uint8)
            # Only rank zero receives data. Give the other completion flags
            # distinct, locally allocated addresses in place of remote peers.
            flags = torch.zeros((64, d.SYM_HEADER), dtype=torch.int32)
            peers = torch.arange(64) * (4 * d.SYM_HEADER) + flags.data_ptr()
            peers[0] = buf.data_ptr()
            hits = (torch.arange(rows) * 16 + 2).to(torch.uint32)
            queue = torch.zeros((32, 3), dtype=torch.int32)
            queue[0, 2] = live
            state = torch.zeros(d.ST_TOTAL, dtype=torch.int32)

            # FP4 E2M1 code 2 is one, with UE8M0 exponents set to 127.
            a = torch.zeros((rows, k // 2), dtype=torch.int8)
            w = torch.zeros((7 * h, k // 2), dtype=torch.int8)
            sf = torch.full((k // 64, rows), 0x7F7F, dtype=torch.uint16)
            sw = torch.full((7 * k // 64, h), 0x7F7F, dtype=torch.uint16)
            bits = ((torch.arange(h)[None, :] >> torch.arange(live)[:, None]) & 1).to(torch.int8)
            for b in range(live):
                one = 2 << (4 * (b % 2))
                a[b, b // 2] = one
                w[:h, b // 2] |= one * bits[b]

            begin = 4 * (d.SYM_HEADER + stride + out)
            result = buf[begin : begin + cap * 6 * h * 2].view(torch.bfloat16).view(cap, 6, h)
            expected = torch.zeros_like(result)
            expected[:live, 2] = bits
            for bm in (32, 64, 128):
                with self.subTest(bm=bm):
                    buf.zero_()
                    state.zero_()
                    state[d.ST_SLOT1 + d.C_N_BIG2] = 1
                    fn = compile_projection(True, bm, cap, rows, 32)
                    fn(a, sf, w, sw, a.view(torch.uint8), sf, hits, queue, peers, state, 0)
                    torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_projection_wave_boundary(self):
        """Verify early stripes, the final epoch release and the no-work path."""
        from tilescale.ppu.ep64 import ep64_decode as d
        from tilescale.ppu.ep64.w4a4 import compile_projection

        with torch.device("cuda"):
            cap, bm, tiles = 1536, 128, 54
            rows = tiles * bm
            g = torch.Generator(device="cuda").manual_seed(127)

            def packed(*shape):
                return torch.randint(-128, 128, shape, dtype=torch.int8, generator=g)

            a = packed(rows, d.H // 2)
            sa = torch.full((d.H // 64, rows), 0x7B7A, dtype=torch.uint16)
            w1 = packed(14 * d.I, d.H // 2)
            s1 = torch.full((7 * d.H // 64, 2 * d.I), 0x797B, dtype=torch.uint16)
            w2 = packed(7 * d.H, d.I // 2)
            s2 = torch.full((7 * d.I // 64, d.H), 0x797B, dtype=torch.uint16)
            q = torch.empty((rows, d.I // 2), dtype=torch.uint8)
            sf = torch.empty((d.I // 64, rows), dtype=torch.uint16)
            queue = torch.zeros((tiles, 3), dtype=torch.int32)
            tile = torch.arange(tiles)
            queue[:, 0] = tile % 7
            queue[:, 1] = tile * bm
            queue[:, 2] = bm - (tile * 17 % bm)
            slot = torch.arange(rows)
            hits = ((slot // 6) * 16 + slot % 6).to(torch.uint32)
            state = torch.zeros(d.ST_TOTAL, dtype=torch.int32)
            _, _, _, _, off, _, stride, size = d._ep64_sym_layout(cap, 6, 8, True)
            buf = torch.zeros(size, dtype=torch.uint8)
            flags = torch.zeros((d.R, d.SYM_HEADER), dtype=torch.int32)
            peers = torch.arange(d.R) * (4 * d.SYM_HEADER) + flags.data_ptr()
            peers[0] = buf.data_ptr()
            start = 4 * (d.SYM_HEADER + stride + off)
            result = buf[start : start + cap * 6 * d.H * 2].view(cap * 6, 20, 512)
            notification = buf.view(torch.int32)[d.SYM_RET_FLAG_OFF]
            tail = (q, sf, hits, queue, peers, state, 0)
            up_args = (a, sa, w1, s1, *tail)
            dn_args = (q.view(torch.int8), sf, w2, s2, *tail)
            dn = [compile_projection(True, bm, cap, rows, tiles, wave=i) for i in range(3)]
            folded = compile_projection(True, bm, cap, rows, tiles, wave=1, fold=True)
            for count in (0, 4, 5, 13, 27, 28, 49, 50, 51, 52, 53, 54):
                with self.subTest(count=count):
                    up = [compile_projection(False, bm, cap, rows, tiles, wave=i, unroll_ring=count <= 28) for i in range(3)]

                    def reset(count=count):
                        state.zero_()
                        state[d.ST_SLOT1 + d.C_N_BIG] = count
                        state[d.ST_SLOT1 + d.C_N_BIG2] = count
                        q.fill_(0xAA)
                        sf.zero_()
                        flags.zero_()
                        notification.zero_()
                        result.fill_(0xCC)

                    reset()
                    up[0](*up_args)
                    dn[0](*dn_args)
                    ref = (q.clone(), sf.clone(), result.clone())
                    reset()
                    up[1](*up_args)
                    # Read the prefix before computing the tail to expose
                    # consumers of unavailable intermediate rows.
                    dn[1](*dn_args)
                    self.assertEqual(state[d.ST_SLOT1 + d.C_FC2_DONE].item(), 0)
                    self.assertEqual(notification.item(), 0)
                    self.assertEqual(flags.count_nonzero().item(), 0)
                    early = count * 20 % 78 if count >= 5 and count % 13 else 0
                    expected = torch.full_like(result, 0xCC)
                    for j in range(early):
                        r = j // 20 * bm
                        expected[r : r + bm, j % 20] = ref[2][r : r + bm, j % 20]
                    self.assertTrue(torch.equal(result, expected))
                    result.fill_(0xCC)
                    folded(*dn_args)
                    self.assertTrue(torch.equal(result, expected))
                    self.assertEqual(state[d.ST_SLOT1 + d.C_FC2_DONE].item(), 0)
                    self.assertEqual(notification.item(), 0)
                    self.assertEqual(flags.count_nonzero().item(), 0)
                    up[2](*up_args)
                    dn[2](*dn_args)
                    for actual, want in zip((q, sf, result), ref):
                        self.assertTrue(torch.equal(actual, want))
                    self.assertEqual(state[d.ST_SLOT1 + d.C_FC2_DONE].item(), 78)
                    self.assertEqual(notification.item(), 1)
                    self.assertTrue(torch.all(flags[1:, d.SYM_RET_FLAG_OFF] == 1).item())


if __name__ == "__main__":
    unittest.main()
