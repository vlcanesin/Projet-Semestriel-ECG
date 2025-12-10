import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import wandb
from training.wandb import train_with_cv
from training.models.modelGeneration import VGG_RNN
from training.utils import get_data_task3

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

    X, y, groups = get_data_task3(type="patient")
    X = torch.cat(X[:1], dim=0)             # concatenate train and validation
    y = torch.cat(y[:1], dim=0)             # concatenate train and validation
    groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = optim.Adam

    project_name = "vgg_rnn_test"
    yaml_path = "./training/sweeps/yaml/vgg_rnn.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)

    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)
    wandb.agent(
        sweep_id, 
        function=lambda: train_with_cv(
            project_name, X, y, make_vgg_rnn, loss_fn, optimizer_class, loss_fn, callbacks=[], groups=groups
        ),
        count=5
    )