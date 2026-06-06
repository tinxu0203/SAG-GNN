import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import  List, Sequence


def MLP_LN(channels:Sequence[int],do_ln:bool=True)-> nn.Sequential:
    n=len(channels)
    layers:List[nn.Module]=[]
    for i in range(1,n):
        layers.append(nn.Linear(channels[i-1],channels[i]))
        if i < (n-1):
            if do_ln:
                layers.append(nn.LayerNorm([channels[i]],elementwise_affine=True))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class PreAttention(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.layer_norm_s = nn.LayerNorm(embed_dim)
        self.layer_norm_d = nn.LayerNorm(embed_dim)

        # Learnable weights for queries, keys, and values
        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_proj = nn.Linear(embed_dim, embed_dim)
        self.value_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self,Fs,Fd):

        head_dim = self.embed_dim // self.num_heads
        scaling = head_dim ** -0.5
        Fs_norm = self.layer_norm_s(Fs)
        Fd_norm = self.layer_norm_d(Fd)
        # Compute queries, keys, and values
        N,_=Fs.shape
        Q = self.query_proj(Fs_norm).view(N, self.num_heads, head_dim).permute(1,0,2)
        K = self.key_proj(Fd_norm).view(N, self.num_heads, head_dim).permute(1,0,2)
        V = self.value_proj(Fd_norm).view(N, self.num_heads, head_dim).permute(1,0,2)

        return Q,K,V,scaling

class BiCrossDomainAlignment(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 8):
        super().__init__()
        self.embed_dim = embed_dim
        self.alpha=nn.Parameter(torch.ones(num_heads,1,1))
        self.preAtt=PreAttention(embed_dim,num_heads)
        self.FFN = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*2),
            nn.LayerNorm(2*embed_dim,elementwise_affine=True),    
            nn.GELU(),                        
            nn.Linear(embed_dim*2, embed_dim) 
        )
        self.output_proj = nn.Linear(embed_dim, embed_dim)
    
    def forward(self, F_s: torch.Tensor, F_d: torch.Tensor) -> torch.Tensor:
        N,embed_dim = F_s.shape
        Q,K,V,_=self.preAtt(F_s,F_d)

        Q = F.normalize(Q, dim=1)
        K = F.normalize(K, dim=1)
        # Compute scaled dot-product attention
        attn_scores = torch.matmul(Q.transpose(-2,-1), K) * self.alpha
        A = F.softmax(attn_scores, dim=-1)  # Feature correlation matrix A
        # Weighted sum of values
        F_s_align = torch.matmul(A, V.transpose(-1,-2)).permute(2,0,1).reshape(N,embed_dim)
        # Output projection
        F_s_align = self.output_proj(F_s_align)
        F_s_align = torch.cat([F_s,F_s_align],dim=-1)
        F_s_align =  F_s + self.FFN(F_s_align)
        return F_s_align
    
class ComplementaryFusion(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 8):
        super().__init__()
        self.num_heads=num_heads
        self.preAtt = PreAttention(embed_dim,num_heads)
        self.FFN = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*2),
            nn.LayerNorm(2*embed_dim,elementwise_affine=True),    
            nn.GELU(),                        
            nn.Linear(embed_dim*2, embed_dim) 
        )
        self.output_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self,F_s,F_d):
        N,embed_dim=F_s.shape
        Q,K,V,scaling=self.preAtt(F_d,F_s)
        # Compute scaled dot-product attention
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * scaling
        A = F.softmax(attn_scores, dim=-1)  # Feature correlation matrix A
        # Weighted sum of values
        F_fusion = torch.matmul(A, V).permute(1,0,2)
        F_fusion = F_fusion.reshape(N, embed_dim)
        # Output projection
        F_fusion = self.output_proj(F_fusion)
        F_fusion = torch.cat([F_d,F_fusion],dim=-1)
        F_fusion = F_d + self.FFN(F_fusion)
        return F_fusion

class FeatureFusion(nn.Module):
    def __init__(self, embed_dim: int = 512, num_heads: int = 8):
        super().__init__()
        self.CDA = BiCrossDomainAlignment(embed_dim,num_heads)
        self.SAF = ComplementaryFusion(embed_dim,num_heads)
    
    def forward(self,F_s,F_d):

        F_d=F_d.permute(0,2,1).squeeze(0)
        F_s_align1=self.CDA(F_s,F_d)
        F_s_align2=self.CDA(F_d,F_s)
        F_fusion=self.SAF(F_s_align2,F_s_align1)
        return F_fusion.unsqueeze(0).permute(0,2,1)