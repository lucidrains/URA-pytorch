from __future__ import annotations

from torch import Tensor
from torch.nn import Module

from torch_einops_utils.shape import default
from transfusion_pytorch import ExpertRoute, Transformer

# classes

class WAV(Module):
    def __init__(
        self,
        *,
        dim = 256,
        depth = 4,
        heads = 4,
        dim_head = 64,
        ff_dim_inner = 1024,
        num_experts = 3,
        transformer_kwargs: dict | None = None
    ):
        super().__init__()

        default_transformer_kwargs = dict(
            ff_swiglu = True,
            ff_kwargs = dict(bias = False),
            attn_kwargs = dict(gate_values = False, softcap_value = None),
            unet_skips = False,
            qk_rmsnorm = False,
            use_ada_norm = False,
            use_attn_res = False
        )

        self.transformer = Transformer(
            dim = dim,
            depth = depth,
            heads = heads,
            dim_head = dim_head,
            ff_dim_inner = ff_dim_inner,
            num_experts = num_experts,
            **(default_transformer_kwargs | default(transformer_kwargs, dict()))
        )

    def forward(
        self,
        tokens: Tensor,
        *,
        expert_ids: ExpertRoute | Tensor | None = None,
        attn_mask: Tensor | None = None,
        rotary_emb: Tensor | None = None,
        **kwargs
    ) -> Tensor:
        return self.transformer(
            tokens,
            expert_ids = expert_ids,
            attn_mask = attn_mask,
            rotary_emb = rotary_emb,
            **kwargs
        )

class URA(Module):
    def __init__(
        self,
        wav: WAV | dict | None = None
    ):
        super().__init__()

        wav = default(wav, dict())
        if isinstance(wav, dict):
            wav = WAV(**wav)

        self.wav = wav

    def forward(
        self,
        tokens: Tensor,
        **kwargs
    ) -> Tensor:
        return self.wav(tokens, **kwargs)
