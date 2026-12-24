"""Run the original RSInfer EP8 prefill regression through the TileScale factory.

Only the candidate is rebound. Input generation, reference kernels, BF16
bit comparisons, counter tests, graph replay and timing stay in the driver.
"""

from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys

from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe
from tilescale.ppu.megamoe.config import PREFILL_BUCKETS
from tilescale.ppu.megamoe.contract import validate_experts


class Candidate:
    def __init__(self, dg):
        self.plans = {}

    def compatible(self, buf, pairs, taken):
        # The driver's one symmetric workspace is shared by all graph buckets.
        validate_experts(MegaMoEConfig.rsinfer(PREFILL_BUCKETS[-1]), buf.buffer.device, *pairs, taken, aligned=True)
        for rows in PREFILL_BUCKETS:
            self.plans[rows] = create_megamoe(
                MegaMoEConfig.rsinfer(rows),
                profile="prefill",
                group=buf.group,
                device=buf.buffer.device,
                workspace=buf,
            )
        return True

    def try_run(self, buf, rows, x, ids, scores, pairs, out, taken, limit):
        plan = self.plans[rows]
        if plan.workspace is not buf or limit != plan.config.activation_clamp:
            raise ValueError("Unexpected EP8 benchmark workspace or clamp")
        plan(x, ids, scores, *pairs, taken, out)
        return True


if __name__ == "__main__":
    repo = Path(os.environ["RSINFER_ROOT"]).resolve()
    path = repo / "tests/gpu/ds1017_bench/bench_ep8_prefill.py"
    sys.path.insert(0, str(repo / "engine"))
    spec = spec_from_file_location("rsinfer_prefill", path)
    bench = module_from_spec(spec)
    spec.loader.exec_module(bench)
    bench.EP8Prefill = Candidate
    bench.main()
