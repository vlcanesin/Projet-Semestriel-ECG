import torch
import torch.nn as nn
from training.trainfuncs import EarlyStoppingCallback
from training.wandb import train_with_cv
import wandb
import yaml

from training.models.CNN_att import ECG_att
from training.utils import get_data_task3
from utils.seed import set_seed

if __name__ == "__main__":
    set_seed(42)

    # Données
    X, y, groups = get_data_task3(type="patient")
    X = torch.cat(X[:1], dim=0)             # concatenate train and validation
    y = torch.cat(y[:1], dim=0)             # concatenate train and validation
    groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "CNN-att-oneconfig-crossval-patient-seeded"
    yaml_path = "./training/sweeps/yaml/cnn_att_oneconfig.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    # Launch agent
    wandb.agent(
        sweep_id, 
        function=lambda: train_with_cv(
            project_name, X, y, 
            ECG_att, loss_fn, optimizer_class, metric_fn, 
            [EarlyStoppingCallback(patience=10, min_delta=0)],
            groups=groups
        ), 
        count=30
    )