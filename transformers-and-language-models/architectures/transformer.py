"""


Author: Manuel Paez
Date: December 7th, 2026
"""
import numpy as np
import torch
import torch.nn as nn 


class FeedForwardNetwork(nn.Module):
    def __init__(self, dim_embed):
        super().__init__()

        self.Linear1 = nn.Linear(dim_embed, dim_embed, bias=False)
        self.Linear2 = nn.Linear(dim_embed, dim_embed, bias=False)

    def forward(self, H):
        H = torch.gelu(self.Linear1(H))
        output = self.Linear2(H)
        return output 

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, dim_embed):
        super().__init__()

        assert dim_embed % num_heads == 0 
        self.num_heads, self.dim_embed = num_heads, dim_embed
        self.dim_head = self.dim_embed // self.num_heads 

        self.Wq = nn.Linear(dim_embed, dim_embed, bias=False)
        self.Wk = nn.Linear(dim_embed, dim_embed, bias=False)
        self.Wv = nn.Linear(dim_embed, dim_embed, bias=False)
        self.Wo = nn.Linear(dim_embed, bias=False)

    def forward(self, H):
        B, T, _ = H.shape 

        Q = self.Wq(H).reshape(B, T, self.num_heads, self.dim_head).transpose(1, 2) 
        K = self.Wk(H).reshape(B, T, self.num_heads, self.dim_head).transpose(1, 2) 
        V = self.Wv(H).reshape(B, T, self.num_heads, self.dim_head).transpose(1, 2) 

        S = Q @ K.tranpose(-2, -1) / np.sqrt(self.dim_head) 
        C = torch.triu(torch.ones(T, T, device=H.device, dtype=torch.bool), diagonal=1)
        S = S.masked_fill(C, float('-inf'))

        A = torch.softmax(S, dim=-1)
        Z = A @ V 
        Z = Z.reshape(B, T, self.dim_embeds)
        output = self.Wo(Z)
        return output 

class TransformerLayer(nn.Module):
    def __init__(self, num_heads, dim_embed):
        super().__init__()

        self.Norm1 = nn.LayerNorm(dim_embed)
        self.MHA = MultiHeadAttention(num_heads, dim_embed)
        self.Norm2 = nn.LayerNorm(dim_embed)
        self.FFN = FeedForwardNetwork(dim_embed)

    def forward(self, H):
        H = H + self.MHA(self.Norm1(H))
        H = H + self.FFN(self.Norm2(H))
        return H 

class Transformer(nn.Module):
    def __init__(self, num_heads, dim_embed, num_layers, vocab_size, max_seq_len, ):
        super().__init__()

        self.vocab_embedding = nn.Embedding(vocab_size, dim_embed)
        self.position_embedding = nn.Embedding(max_seq_len, dim_embed)

        self.layers = nn.ModuleList([TransformerLayer(num_heads, dim_embed) 
                                     for _ in range(num_layers)])

        self.norm = nn.LayerNorm(dim_embed)
        self.lm_head = nn.Linear(dim_embed, vocab_size)

    def forward(self, tokens):
        B, T = tokens.shape
        positions = torch.arange(T, device=tokens.device)
        H = self.vocab_embedding(tokens)
        H = H + self.position_embedding(positions)

        for layer in self.layers:
            H = layer(H)
        H = self.norm(H)
        logits = self.lm_head(H)
        return logits 
