
import torch
import matplotlib.pyplot as plt

from transformers_and_language_models.architectures.transformer import Transformer
from transformers_and_language_models.pretraining.dataset import get_dataloaders
from transformers_and_language_models.pretraining.training import train
from transformers_and_language_models.pretraining.validate import validate

def main():

    history = {"train_steps": [],
               "train_loss": [],
               "val_steps": [],
               "val_loss": [],
               "val_perplexity": [], 
               "val_accuracy": [],
               "learning_rate": []
    }

    # Hyperparemters
    batch_size = 10
    seq_len = 128
    dim_embed = 128
    num_heads = 4
    num_layers = 4
    learning_rate = 3e-4
    num_epochs = 5

    # Device
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available()
                          else "cpu")

    print(device)

    # Dataset
    train_loader, validate_loader, vocab_size = get_dataloaders(path="data/input.txt",
                                                                seq_len=seq_len,
                                                                batch_size=batch_size)

    # Model
    model = Transformer(vocab_size=vocab_size,
                        dim_embed=dim_embed,
                        num_heads=num_heads,
                        num_layers=num_layers,
                        max_seq_len=seq_len).to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=learning_rate)

    # Training and validation
    global_step = 0

    for epoch in range(num_epochs):

        train_loss = train(model, train_loader, optimizer, device)
        valid_metrics = validate(model, validate_loader, device)

        global_step += len(train_loader)

        val_loss = valid_metrics["loss"]
        val_perplexity = valid_metrics["perplexity"]
        val_accuracy = valid_metrics["accuracy"]

        # Record metrics
        history["train_steps"].append(global_step)
        history["train_loss"].append(train_loss)

        history["val_steps"].append(global_step)
        history["val_loss"].append(val_loss)
        history["val_perplexity"].append(val_perplexity)
        history["val_accuracy"].append(val_accuracy)

        history["learning_rate"].append(optimizer.param_groups[0]["lr"])

        print(f"Epoch {epoch + 1}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val PPL: {val_perplexity:.4f} | "
              f"Accuracy: {val_accuracy:.2%}")

    return model, history

if __name__ == "__main__":
    model, history = main()