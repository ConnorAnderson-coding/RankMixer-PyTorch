import torch
import torch.nn as nn
from rankmixer_block import RankMixerBlock

class RankMixerEncoder(nn.Module):
    # ===========================================================
    # Rank Mixer Encoder is stacked by several Rank Mixer Block
    # ===========================================================

    def __init__(
        self,
        num_layers,
        num_tokens,
        d_model,
        num_heads,
        ffn_mult,
        ffn_dropout=0.0,
        ln_style="pre",
        use_moe=False,
        num_experts=4,
        l1_coef=0.0,
        sparsity_ratio=1.0,
        use_dtsi=True,
        routing_type="relu_dtsi",
        use_final_ln=True,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.use_final_ln = bool(use_final_ln)
        self.blocks = nn.ModuleList([
            RankMixerBlock(
                num_tokens = num_tokens,
                d_model = d_model,
                num_heads = num_heads,
                ln_style = ln_style,
                use_moe = use_moe,
                ffn_mult = ffn_mult,
                ffn_dropout = ffn_dropout,
                num_experts = num_experts,
                l1_coef = l1_coef,
                sparsity_ratio = sparsity_ratio,
                use_dtsi = use_dtsi,
                routing_type = routing_type
            )
            for i in range(self.num_layers)
        ])
        self.final_ln = nn.LayerNorm(d_model)
        self.moe_loss = None

    def forward(self,x):
        # x = [B,T,D]
        moe_losses = []
        for block in self.blocks:
            x = block(x)
            moe_losses.append(
                block.moe_loss if isinstance(block.moe_loss, torch.Tensor)
                else x.new_tensor(block.moe_loss)
            )

        self.moe_loss = (
            torch.stack(moe_losses).sum()
            if moe_losses else torch.tensor(0.0, device=x.device)
        )
        # out = [B,T,D]
        out = self.final_ln(x) if self.use_final_ln else x
        # out = [B,D]
        out = torch.mean(out,dim=-2,keepdim=False)
        return out
