import torch
import torch.nn as nn

# =================================================================================
# Token Mixing Implementations
# Paper-style and Parameter free, but num_heads(H) must be equal to num_tokens(T)
# Given  x = [B,T,D]
# Return y = [B,H,D] = [B,T,D] (H=T)
# =================================================================================
class ParameterFreeTokenMixer(nn.Module):
    def __init__(self,num_tokens,d_model,num_heads):
        super().__init__()
        self.num_tokens = int(num_tokens)   # token的数目
        self.d_model = int(d_model)         # token的embedding的维度数
        self.num_heads = int(num_heads)     # head的个数，等于分割的份数

        if self.num_heads != self.num_tokens:
            raise ValueError("Parameter-free token mixing requires num_heads == num_tokens.")
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads, got d_model=%d num_heads=%d"
                % (self.d_model, self.num_heads)
            )
        
        self.d_head = self.d_model // self.num_heads
    
    def forward(self,x):
        # x = [B,T,d_model]
        B,T,d_model = x.shape
        # [B,T,d_model]->[B,T,H,d_head]->[B,H,T,d_head]->[B,H,T*d_head]->[B,T,d_model]
        mixed = x.reshape(B,T,self.num_heads,self.d_head).transpose(1,2).reshape(B,self.num_heads,T*self.d_head).reshape(B,T,d_model)
        return mixed