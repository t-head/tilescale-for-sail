"""ATREX adapter for the native 16-rank decode contract."""

import os
import torch

from tilescale.ppu.megamoe import MegaMoEConfig, create_megamoe


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = None

    def forward(
        self,
        hidden_states,
        router_weight,
        w_gate_up,
        w_gate_up_scale,
        w_down,
        w_down_scale,
        w_gate_up_bias,
        w_down_bias,
        shared_gate_up_weight,
        shared_down_weight,
        shared_gate_weight,
    ):
        if self.layer is None:
            self.layer = create_megamoe(
                MegaMoEConfig.atrex(16),
                device=hidden_states.device,
                profile=os.environ.get("TILESCALE_EP16_PROFILE", "general"),
            )
        return self.layer(
            hidden_states,
            router_weight,
            w_gate_up,
            w_gate_up_scale,
            w_down,
            w_down_scale,
            w_gate_up_bias,
            w_down_bias,
            shared_gate_up_weight,
            shared_down_weight,
            shared_gate_weight,
        )
