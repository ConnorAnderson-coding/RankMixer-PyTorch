import torch
import torch.nn as nn
import torch.nn.functional as F

# ========================
# Per-Token FFN的经典实现
# 使用两层神经网络+GELU
# Given  x = [B,T,D]
# Return y = [B,T,D]
# ========================
class PerTokenFFN(nn.Module):
    def __init__(self,num_tokens,d_model,mult=4,dropout=0.0):
        super().__init__()

        self.num_tokens = int(num_tokens)   # token的个数
        self.d_model = int(d_model)         # 每个token的Embedding维数，也就是模型处理的维度数
        self.mult = int(mult)               # 扩展因子，隐藏层维度数与输入层维度数的比值
        self.dropout = float(dropout)       # dropout的概率参数

        self.hidden_dim = self.d_model * self.mult  # 隐藏层维度数

        # torch.empty()仅分配内存空间，其中的值为内存中残留的垃圾值，分配速度最快
        # W1 = [T,D,kD]
        self.W1 = nn.Parameter(torch.empty(self.num_tokens,self.d_model,self.hidden_dim))
        # b1 = [T,kD]
        self.b1 = nn.Parameter(torch.zeros(self.num_tokens,self.hidden_dim))

        # W2 = [T,kD,D]
        self.W2 = nn.Parameter(torch.empty(self.num_tokens,self.hidden_dim,self.d_model))
        # b2 = [T,D]
        self.b2 = nn.Parameter(torch.zeros(self.num_tokens,self.d_model))

        # He Kaiming(何恺明)均匀分布初始化
        # ReLU,GELU,Leaky ReLU等激活函数都满足零点附近的不对称性，小于0的一端总是迅速衰减
        # 此处的PerTokenFFN采用了GELU激活函数，因此我们使用何恺明均匀分布初始化
        nn.init.kaiming_uniform_(self.W1,a=0,nonlinearity='relu')
        nn.init.kaiming_uniform_(self.W2,a=0,nonlinearity='relu')

        self.dropout_layer = nn.Dropout(p=self.dropout)

    def forward(self,x):
        # x = [B,T,D]
        # W1 = [T,D,H]
        # [B,T,D]->[B,T,1,D] @ [1,T,D,H] = [B,T,1,H]->[B,T,H]
        # h = [B,T,H]
        h = torch.einsum("btd,tdh->bth",x,self.W1) + self.b1

        h = F.gelu(h)

        if self.dropout > 0.0:
            h = self.dropout_layer(h)

        # h = [B,T,H]
        # W2 = [T,H,D]
        # [B,T,H]->[B,T,1,H] @ [1,T,H,D] = [B,T,1,D]->[B,T,D]
        y = torch.einsum("bth,thd->btd",h,self.W2) + self.b2

        if self.dropout > 0.0:
            y = self.dropout_layer(y)

        return y