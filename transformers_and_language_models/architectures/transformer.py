"""
Transformer.py

Author: Manuel Paez
Date: December 7th, 2026
"""
import numpy as np
import torch
import torch.nn as nn 
import torch.nn.functional as F

class FeedForwardNetwork(nn.Module):
    def __init__(self, dim_embeds):
        super().__init__()

        self.Linear1 = nn.Linear(dim_embeds, 4 * dim_embeds, bias=False)
        self.Linear2 = nn.Linear(4 * dim_embeds, dim_embeds, bias=False)

    def forward(self, H):
        H = F.gelu(self.Linear1(H))
        output = self.Linear2(H)
        return output

class MultiHeadAttention(nn.Module):
    def __init__(self, dim_embed, num_heads):
        super().__init__()

        assert dim_embed % num_heads == 0 
        self.dim_embed, self.num_heads = dim_embed, num_heads
        self.dim_head = dim_embed // num_heads 

        self.Wq = nn.Linear(dim_embed, dim_embed, bias=False)
        self.Wk = nn.Linear(dim_embed, dim_embed, bias=False)
        self.Wv = nn.Linear(dim_embed, dim_embed, bias=False)
        self.Wo = nn.Linear(dim_embed, dim_embed, bias=False)

        self.q_norm = nn.RMSNorm(self.dim_head)
        self.k_norm = nn.RMSNorm(self.dim_head)

    def forward(self, H):
        B, T, _ = H.shape

        Q = self.Wq(H).reshape(B, T, self.num_heads, self.dim_head).transpose(1, 2) 
        K = self.Wk(H).reshape(B, T, self.num_heads, self.dim_head).transpose(1, 2) 
        V = self.Wv(H).reshape(B, T, self.num_heads, self.dim_head).transpose(1, 2) 

        Q, K = self.q_norm(Q), self.k_norm(K)
        S = Q @ K.transpose(-2, -1) / np.sqrt(self.dim_head)
        C = torch.triu(torch.ones(T, T, device=H.device, dtype=torch.bool), diagonal=1)
        S = S.masked_fill(C, float('-inf'))

        A = torch.softmax(S, dim=-1)
        Z = A @ V 
        Z = Z.transpose(1, 2).reshape(B, T, self.dim_embed)
        output = self.Wo(Z)
        return output 

class TransformerLayer(nn.Module):
    def __init__(self, dim_embed, num_heads):
        super().__init__()

        self.Norm1 = nn.RMSNorm(dim_embed)
        self.MHA = MultiHeadAttention(dim_embed, num_heads)
        self.Norm2 = nn.RMSNorm(dim_embed)
        self.FFN = FeedForwardNetwork(dim_embed)

    def forward(self, H):
        H = H + self.MHA(self.Norm1(H))
        H = H + self.FFN(self.Norm2(H))
        return H 

class Transformer(nn.Module):
    def __init__(self, dim_embed, num_heads, vocab_size, max_seq_len, num_layers):
        super().__init__()

        self.vocab_embedding = nn.Embedding(vocab_size, dim_embed)
        self.position_embedding = nn.Embedding(max_seq_len, dim_embed)

        self.layers = nn.ModuleList([TransformerLayer(dim_embed, num_heads) for _ in range(num_layers)])

        self.Norm = nn.RMSNorm(dim_embed)
        self.lm_head = nn.Linear(dim_embed, vocab_size)

    def forward(self, tokens):
        B, T = tokens.shape

        positions = torch.arange(T, device=tokens.device)
        H = self.vocab_embedding(tokens) + self.position_embedding(positions)
        for layer in self.layers:
            H = layer(H)
        logits = self.lm_head(self.Norm(H))
        return logits 

    @torch.no_grad()
    def generate(self, tokens, max_new_tokens, temperature=1.0):
        self.eval()

        for _ in range(max_new_tokens):
            X = tokens[:, -self.max_seq_len:]
            logits = self.forward(X)[:, -1, :]

            #compute + sample next token 
            probs = torch.softmax(logits / temperature, dim=-1)
            next_token = torch.multinomial(probs, 1) 

            # updated sequence
            tokens = torch.cat((tokens, next_token), dim=1)

        return tokens 
