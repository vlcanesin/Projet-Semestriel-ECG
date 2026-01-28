import torch
import torch.nn as nn
import wandb
from training.trainfuncs import EarlyStoppingCallback
from training.wandb import train_with_cv
import yaml

from training.models.CNN_ResNet_task5 import ECG_CNN
from training.utils import get_data_task3

if __name__ == "__main__":
    torch.manual_seed(42)

    # Données
    X, y, groups = get_data_task3(type="patient")
    X = torch.cat(X[:1], dim=0)             # concatenate train and validation
    y = torch.cat(y[:1], dim=0)             # concatenate train and validation
    groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

    # Changer le modèle et le sweep pour prendre en compte la focal loss et le dropout

    # sweep_config = {
    # "method": "bayes",
    # "metric": {
    #     "name": "val_loss",
    #     "goal": "minimize"
    # },
    # "parameters": {
    #     "lr": {"distribution": "log_uniform_values", "min": 5e-6, "max": 2e-3},
    #     "batch_size": {"values": [8, 16, 32]},
    #     "optimizer": {"values": ["adam", "adamw"]},
    #     "weight_decay": {"distribution": "log_uniform_values", "min": 1e-6, "max": 5e-3},
    #     "dropout": {"values": [0.2, 0.3, 0.4, 0.5]},
    #     "focal_alpha": {"distribution": "uniform", "min": 0.25, "max": 1.0},
    #     "focal_gamma": {"values": [1, 2, 3, 4]},
    #     "epochs": {"value": 20},
    #     "project_name": {"value": "test-cv-sweep_CNN_ResNet"}
    #     }
    # }

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "testt-cv-sweep_CNN_ResNet"
    yaml_path = "./training/sweeps/yaml/cnn_resnet_task5.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    # Launch agent
    wandb.agent(
        sweep_id, 
        function=lambda: train_with_cv(
            project_name, X, y, 
            ECG_CNN, loss_fn, optimizer_class, metric_fn, 
            #[EarlyStoppingCallback(patience=10, min_delta=0.001)],
            groups=groups
        ), 
        count=30
    )