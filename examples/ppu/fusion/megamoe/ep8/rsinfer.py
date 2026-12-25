"""Bind RSInfer's collective comparison driver to the public TileScale API.

The supplied compare-r8-collective.py owns the reference, tolerances, graph
capture, input generation and timings. Only its plan constructor is adapted.
"""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys

from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe, select_schedule


def build(group, capacity, device, *, decode_pipeline=None, peer_return=False, peer_dispatch=False, direct_fc2=False):
    cfg = MegaMoEConfig.rsinfer(capacity)
    profile = os.environ.get("TILESCALE_MEGAMOE_PROFILE", "auto")
    schedule = select_schedule(cfg, profile)
    backend = schedule.backend
    peer = not schedule.uses_process_group
    if (peer_dispatch, peer_return, direct_fc2) != (backend == "tiny", peer, peer):
        raise ValueError(f"Benchmark transport flags disagree with {backend} at capacity {capacity}")
    if decode_pipeline is not None and decode_pipeline != peer:
        raise ValueError(f"Benchmark pipeline flags disagree with {backend}")
    return create_megamoe(cfg, device=device, group=group, profile=profile)


if __name__ == "__main__":
    driver = Path(os.environ["RSI_EP8_BUNDLE"]) / "bench" / "compare-r8-collective.py"
    sys.path.insert(0, str(driver.parent))
    spec = spec_from_file_location("compare_r8_collective", driver)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    module.RoutedExperts = build
    module.main()
