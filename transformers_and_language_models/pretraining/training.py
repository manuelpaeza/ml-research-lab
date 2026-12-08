"""
Training.py

Author: Manuel Paez
Date: December 7th, 2026
"""
import torch 
import torch.nn.functional as F

def train(model, train_loader, optimizer, device):
    model.train()

    total_loss = 0.0
    total_tokens = 0 

    for X, Y in train_loader:
        X, Y = X.to(device), Y.to(device)

        optimizer.zero_grad()
        logits = model(X)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            Y.reshape(-1)
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * Y.numel()
        total_tokens += Y.numel()

    return total_loss / total_tokens 
        