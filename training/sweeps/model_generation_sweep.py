import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import wandb
from training.wandb import train_with_cv
from training.models.modelGeneration import VGG_RNN
from training.utils import get_data_task3

from training.trainfuncs import EarlyStoppingCallback
from training.dataset import AugmentedDataset
from training.augmentation import AddNoise, TimeShift, MagWarping
from utils.seed import set_seed

def make_vgg_rnn(**model_params):
    attention_dim = model_params["initial_kernel_amount"] if model_params["use_attention"] else None
    attention_heads = model_params["attention_heads"]
    attn_head = None
    if attention_dim is not None:
        attn_head = nn.MultiheadAttention(embed_dim=attention_dim, num_heads=attention_heads, batch_first=True)

    model_params.pop("attention_dim", None)
    model_params.pop("attention_heads", None)
    model_params.pop("use_attention", None)

    return VGG_RNN(
        input_channels=1,
        num_classes=2,
        seq_len=5000,
        attention_head=attn_head,
        **model_params
    )

if __name__ == "__main__":
    set_seed(42)

    X, y, groups = get_data_task3(type="patient")
    X = torch.cat(X[:1], dim=0)             # concatenate train and validation
    y = torch.cat(y[:1], dim=0)             # concatenate train and validation
    groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "model-generation-crossval-patient-seeded-augmented"
    yaml_path = "./training/sweeps/yaml/vgg_rnn.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)

    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    wandb.agent(
        sweep_id, 
        function=lambda: train_with_cv(
            project_name, X, y, make_vgg_rnn, 
            loss_fn, optimizer_class, metric_fn,
            AugmentedDataset, 
            {
                "p": 1.0,
                "augmentations": [
                    AddNoise(noise_level=0.03, prob=0.175),   # 0.1 -> 0.03
                    TimeShift(max_shift=500, prob=0.06),
                    MagWarping(n_knots=12, sigma=0.2, prob=0.13)
                ]
            },
            [EarlyStoppingCallback(patience=10, min_delta=0)],
            groups=groups
        ), 
        count=30
    )