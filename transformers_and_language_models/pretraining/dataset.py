"""


Author: Manuel Paez
Date: December
"""

import torch
import tiktoken 
from torch.utils.data import Dataset, DataLoader 

class TokenDataset(Dataset):
    def __init__(self, tokens, seq_len):
        self.tokens = tokens
        self.seq_len = seq_len 

    def __len__(self):
        return len(self.tokens) - self.seq_len 

    def __getitem__(self, idx):
        X = self.tokens[idx:idx + self.seq_len]
        Y = self.tokens[idx + 1:idx + self.seq_len + 1]
        return X, Y 

def get_dataloaders(path, seq_len, batch_size):
    tokenizer = tiktoken.get_encoding("gpt2")

    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    tokens = torch.tensor(tokenizer.encode_ordinary(text), dtype=torch.long)
    n = int(0.8 * len(tokens))

    train_dataset = TokenDataset(tokens[:n], seq_len)
    valid_dataset = TokenDataset(tokens[n:], seq_len)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, valid_loader, tokenizer.n_vocab 