import torch
import torch.nn as nn
import wandb
from training.trainfuncs import EarlyStoppingCallback
from training.wandb import train_with_cv
import yaml

from training.models.Restnet1D import CNN1D
from training.utils import get_data_task3

if __name__ == "__main__":
    torch.manual_seed(42)

    # Données
    X, y, groups = get_data_task3(type="patient")
    X = torch.cat(X[:1], dim=0)             # concatenate train and validation
    y = torch.cat(y[:1], dim=0)             # concatenate train and validation
    groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "test-cv-sweep_CNN1D-111"
    yaml_path = "./training/sweeps/yaml/resnet1d.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    # Launch agent
    wandb.agent(
        sweep_id, 
        function=lambda: train_with_cv(
            project_name, X, y, 
            CNN1D, loss_fn, optimizer_class, metric_fn, 
            #[EarlyStoppingCallback(patience=10, min_delta=0.001)],
            groups=groups
        ), 
        count=30
    )