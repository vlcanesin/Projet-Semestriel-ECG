import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import wandb
from training.wandb import train_with_cv
from training.Models.modelGeneration import VGG_RNN

def make_vgg_rnn(**model_params):
    attention_dim = None if model_params["attention_dim"] == "none" else model_params["attention_dim"]
    attention_heads = model_params["attention_heads"]
    attn_head = None
    if attention_dim is not None:
        attn_head = nn.MultiheadAttention(embed_dim=attention_dim, num_heads=attention_heads, batch_first=True)

    model_params.pop("attention_dim", None)
    model_params.pop("attention_heads", None)

    return VGG_RNN(
        input_channels=1,
        num_classes=2,
        seq_len=5000,
        attention_head=attn_head,
        **model_params
    )

if __name__ == "__main__":
    torch.manual_seed(42)

    # Get data (task 3)
    train = pd.read_csv("./data/task3_train_ECG.csv")
    valid = pd.read_csv("./data/task3_val_ECG.csv")

    X_train, y_train = train.iloc[:, 7:5007].to_numpy(), (train.iloc[:, 5007] == "treatemet").to_numpy()
    X_valid, y_valid = valid.iloc[:, 7:5007].to_numpy(), (valid.iloc[:, 5007] == "treatemet").to_numpy()

    X_train, y_train = torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)
    X_valid, y_valid = torch.tensor(X_valid, dtype=torch.float32), torch.tensor(y_valid, dtype=torch.long)

    X_train, X_valid = X_train.unsqueeze(1), X_valid.unsqueeze(1)
    X = torch.cat((X_train, X_valid), dim=0)
    y = torch.cat((y_train, y_valid), dim=0)

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = optim.Adam

    project_name = "vgg_rnn"
    yaml_path = "./training/sweeps/vgg_rnn.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)
    wandb.agent(sweep_id, function=lambda: train_with_cv(project_name, X, y, make_vgg_rnn, loss_fn, optimizer_class, loss_fn), count=5)