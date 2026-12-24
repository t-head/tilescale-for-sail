import pytest

from tilescale.ppu.profiler.regression import compare, fingerprints, overlap, summarize
from tilescale.ppu.jit import fingerprint


def test_summary():
    baseline = {"configuration": {}, "cases": {"op": {"p50_us": 10, "p95_us": 20}}}
    row = summarize([{"p50_us": n, "p95_us": n * 2} for n in (11, 10, 1000)])
    assert row == {"p50_us": 11, "p95_us": 22}
    assert compare(baseline, {"configuration": {}, "cases": {"op": row}}) == ["op p50_us: 10 -> 11"]
    with pytest.raises(ValueError):
        compare(baseline, {"configuration": {"tokens": 128}})
    assert overlap(8, 6, 11)["overlap"] == 0.5


def test_fingerprint(tmp_path):
    import sys

    file = tmp_path / "kernel.hg"
    file.write_text("first")
    a = fingerprints([file])
    b = fingerprint(sys.executable, ["-O3"], [file])
    assert b != fingerprint(sys.executable, ["-O2"], [file])
    file.write_text("second")
    assert a != fingerprints([file])
    assert b != fingerprint(sys.executable, ["-O3"], [file])


def test_compatibility():
    from tilescale.ppu import ipc, sailshmem
    from tilescale.ppu.runtime import transport
    from tilescale.ppu.ep16 import window

    assert ipc is transport.ipc
    assert sailshmem is transport.sailshmem
    assert window.FabricWindow is transport.fabric.FabricWindow
