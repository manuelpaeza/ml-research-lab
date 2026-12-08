"""
Validate.py

Author: Manuel Paez
Date: December 7th, 2026
"""
import math
import torch 
import torch.nn.functional as F

@torch.no_grad 
def validate(model, valid_loader, device):
    model.eval()

    total_loss = 0.0
    total_tokens = 0 
    total_correct = 0

    for X, Y in valid_loader:
        X, Y = X.to(device), Y.to(device)

        logits = model(X)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            Y.reshape(-1)
        )

        predictions = logits.argmax(dim=-1)

        total_correct += (predictions == Y).sum().item()
        total_loss += loss.item() * Y.numel()
        total_tokens += Y.numel()

    val_loss = total_loss / total_tokens
    val_perplexity = math.exp(val_loss)
    val_accuracy = total_correct / total_tokens

    return {"loss": val_loss, "perplexity": val_perplexity, "accuracy": val_accuracy}
