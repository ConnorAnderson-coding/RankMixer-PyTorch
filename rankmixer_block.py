import torch
import torch.nn as nn
from rankmixer_layers.token_mixing import ParameterFreeTokenMixer
from rankmixer_layers.per_token_ffn import PerTokenFFN
from rankmixer_layers.sparse_moe import PerTokenSparseMoE

# ====================================
# Implementations of RankMixer Block
# Given  x = [B,T,D]
#   Token Mixing -> [B,H,D]=[B,T,D]
#   Add & Norm 1 -> [B,T,D]
#   Per-Token FFN -> [B,T,D]
#   Add & Norm 2 -> [B,T,D]
# Return out = [B,T,D]
# ====================================
class RankMixerBlock(nn.Module):
    def __init__(self,
                 num_tokens,
                 d_model,
                 num_heads,
                 ln_style="pre",
                 use_moe = False,
                 ffn_mult = 4,
                 ffn_dropout = 0.0,
                 num_experts = 4,
                 l1_coef = 0.0,
                 sparsity_ratio = 1.0,
                 use_dtsi = True,
                 routing_type = 'relu'
                 ):
        super().__init__()

        # =====================
        # Token Mixing Modules
        # =====================
        self.num_tokens = int(num_tokens)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)

        assert self.d_model % self.num_heads == 0
        assert self.num_heads == self.num_tokens

        self.token_mixer = ParameterFreeTokenMixer(
            num_tokens=self.num_tokens,
            d_model=self.d_model,
            num_heads=self.num_heads
            )
        # =================
        # Add & Norm 1 & 2
        # =================
        self.ln_style = str(ln_style)
        if self.ln_style not in ('pre','post'):
            raise ValueError(f"ln_style must be 'post' or 'pre', but get {self.ln_style}")
        self.layernorm_1 = nn.LayerNorm(self.d_model)
        self.layernorm_2 = nn.LayerNorm(self.d_model)
        # ===========================
        # Per-Token FFN & Sparse MoE
        # ===========================
        self.use_moe = bool(use_moe)
        self.ffn_mult = int(ffn_mult)
        self.ffn_dropout = float(ffn_dropout)
        self.num_experts = int(num_experts)
        self.l1_coef = float(l1_coef)
        self.sparsity_ratio = float(sparsity_ratio)
        self.use_dtsi = bool(use_dtsi)
        self.routing_type = str(routing_type)
        if not use_moe:
            self.ffn = PerTokenFFN(
                num_tokens=self.num_tokens,
                d_model=self.d_model,
                mult=self.ffn_mult,
                dropout=self.ffn_dropout
                )
        else:
            self.ffn = PerTokenSparseMoE(
                num_tokens=self.num_tokens,
                d_model=self.d_model,
                mult=self.ffn_mult,
                num_experts=self.num_experts,
                dropout=self.ffn_dropout,
                l1_coef=self.l1_coef,
                sparsity_ratio=self.sparsity_ratio,
                use_dtsi=self.use_dtsi,
                routing_type=self.routing_type
            )

    def forward(self,x,):
        loss = torch.tensor(0.0, device=x.device)
        if self.ln_style == "post":
            y = self.token_mixer(x)
            x = self.layernorm_1(x + y)
            if self.use_moe:
                z,loss = self.ffn(x)
            else:
                z = self.ffn(x)
            out = self.layernorm_2(x + z)
        elif self.ln_style == "pre":
            y = self.token_mixer(self.layernorm_1(x))
            x = x + y
            if self.use_moe:
                z,loss = self.ffn(self.layernorm_2(x))
            else:
                z = self.ffn(self.layernorm_2(x))
            out = x + z
        self.moe_loss = loss
        return out
            