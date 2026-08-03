import torch
import torch.nn as nn

# ===============================================
# Tokenization Implementation
# Given     x = [B,d_emb] = [B,L]
# Return    t = [B,num_tokens,d_token] = [B,T,D]
# ===============================================

class Tokenizer(nn.Module):
    def __init__(self,d_emb,num_tokens,d_token):
        super().__init__()
        assert d_emb % num_tokens == 0

        self.d_emb = int(d_emb)
        self.num_tokens = int(num_tokens)
        self.d_slice = self.d_emb // self.num_tokens
        self.d_token = d_token

        # W = [T,d,D]
        self.W = nn.Parameter(torch.empty(self.num_tokens,self.d_slice,self.d_token))
        nn.init.kaiming_uniform_(self.W,a=0,nonlinearity='relu')
        # b = [T,D]
        self.b = nn.Parameter(torch.zeros(self.num_tokens,self.d_token))

    def forward(self,x):
        # x = [B,L]
        B,L = x.shape
        # x = [B,T,d]
        x = x.reshape(B,self.num_tokens,self.d_slice)
        t = torch.einsum("btd,tdD->btD",x,self.W) + self.b
        return t