import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================
# Sparse MoE Variants of Per-Token FFN
# Given  x = [B,T,D]
# Return y = [B,T,D] 
# =====================================
class PerTokenSparseMoE(nn.Module):
    def __init__(self,num_tokens,d_model,mult=4,num_experts=4,
                 dropout=0.0,l1_coef=0.0,sparsity_ratio=1.0,use_dtsi=True,routing_type='relu'):
        super().__init__()
        # ==========================
        # 1.记录初始化参数并完成类型转换
        # ==========================
        self.num_tokens = int(num_tokens)   # token的个数
        self.d_model = int(d_model)         # 每个token的Embedding维数
        self.mult = int(mult)               # 扩展因子，隐藏层维度与输入维度的比值
        self.hidden_dim = self.d_model * self.mult  # 隐藏层维度
        self.num_experts = int(num_experts) # 每个token的专家个数
        self.dropout = float(dropout)       # Dropout层处理神经元输出时的随机失活概率
        self.l1_coef = float(l1_coef)       # L1正则化的正则化系数(Regularization Coefficient)
                                            # L1正则化(L1 Regularization)倾向于找到尖锐的极小值，并且把权重参数直接置零
        self.sparsity_ratio = float(sparsity_ratio) # 稀疏比例，用于计算L1正则项的缩放因子。
                                                    # 稀疏比例越低，则缩放因子越大，L1正则项越大，会有更多的专家权重被置零
        self.use_dtsi = bool(use_dtsi)  # 是否使用原论文中的dense training/sparse inferrence策略
                                        # 换句话说，是否决定在训练时激活更多的专家以充分训练，在推理时激活更少的专家以减少计算成本
        self.routing_type = str(routing_type).lower()   # 路由类型。一般来说，路由都是一个轻量级的单层神经网络。
                                                        # 路由网络的输出会经过一个函数，这里可以选择'relu'或'softmax'函数
                                                        # 'relu'属于硬门控激活函数：抛弃负值，全量保留正值
                                                        # 'softmax'属于归一化函数：计算各个专家权重的相对大小
        # ===================
        # 2.专家神经网络的初始化
        # ===================
        # W1 = [T,E,D,H]
        self.W1 = nn.Parameter(torch.empty(self.num_tokens,self.num_experts,self.d_model,self.hidden_dim))
        nn.init.kaiming_uniform_(self.W1,a=0,nonlinearity='relu')
        # b1 = [T,E,H]
        self.b1 = nn.Parameter(torch.zeros(self.num_tokens,self.num_experts,self.hidden_dim))
        # W2 = [T,E,H,D]
        self.W2 = nn.Parameter(torch.empty(self.num_tokens,self.num_experts,self.hidden_dim,self.d_model))
        nn.init.kaiming_uniform_(self.W2,a=0,nonlinearity='relu')
        # b2 = [T,E,D]
        self.b2 = nn.Parameter(torch.zeros(self.num_tokens,self.num_experts,self.d_model))

        # ==============================================================================================
        # 3.门控神经网络的初始化(此处考虑了DTSI策略，准备了两个门控网络)
        # self.gate_train_w 和 self.gate_train_b 是训练时使用的门控网络，它倾向于激活更多的专家参与决策，以充分训练
        # self.gate_infer_w 和 self.gate_infer_b 是推理时使用的门控网络，它倾向于激活更少的专家参与决策，以节约成本
        # ==============================================================================================
        # gate_train_w = [T,D,E]
        self.gate_train_w = nn.Parameter(torch.empty(self.num_tokens,self.d_model,self.num_experts))
        nn.init.kaiming_uniform_(self.gate_train_w,a=0,nonlinearity='relu')
        # gate_train_b = [T,E]
        self.gate_train_b = nn.Parameter(torch.zeros(self.num_tokens,self.num_experts))

        if self.use_dtsi:
            # gate_infer_w = [T,D,E]
            self.gate_infer_w = nn.Parameter(torch.empty(self.num_tokens,self.d_model,self.num_experts))
            nn.init.kaiming_uniform_(self.gate_infer_w,a=0,nonlinearity='relu')
            # gate_infer_b = [T,E]
            self.gate_infer_b = nn.Parameter(torch.zeros(self.num_tokens,self.num_experts))

    def forward(self,x):
        # x = [B,T,D]
        # W1 = [T,E,D,H]
        # b1 = [T,E,H]
        h = torch.einsum("btd,tedh->bteh",x,self.W1) + self.b1
        h = F.gelu(h)
        h = F.dropout(h,p=self.dropout,training=self.training)

        # h = [B,T,E,H]
        # W2 = [T,E,H,D]
        # b2 = [T,E,D]
        expert_out = torch.einsum("bteh,tehd->bted",h,self.W2) + self.b2
        expert_out = F.dropout(expert_out,p=self.dropout,training=self.training)

        # x = [B,T,D]
        # gate_train_w = [T,D,E]
        # gate_train_b = [T,E]
        gate_train_logits = torch.einsum("btd,tde->bte",x,self.gate_train_w) + self.gate_train_b

        if self.routing_type == 'softmax':
            gate_train = F.softmax(gate_train_logits,dim = -1)
        elif self.routing_type == 'relu':
            gate_train = F.relu(gate_train_logits)
        else:
            raise ValueError("Unsupported routing_type: %s" % self.routing_type)
        
        if self.use_dtsi:
            gate_infer_logits = torch.einsum("btd,tde->bte",x,self.gate_infer_w) + self.gate_infer_b
            gate_infer = F.relu(gate_infer_logits)
        else:
            gate_infer = gate_train

        # gate = [B,T,E]
        # expert_out = [B,T,E,D]
        gate = gate_train if self.training else gate_infer
        y = torch.einsum("bte,bted->btd",gate,expert_out)

        scale = 1.0 / max(self.sparsity_ratio,1e-6)
        reg_term = torch.mean(torch.sum(gate_infer,dim=-1,keepdim=False),dim=-1,keepdim=False)
        l1_loss = scale * self.l1_coef * reg_term

        return y,l1_loss