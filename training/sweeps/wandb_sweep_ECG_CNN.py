import torch
import torch.nn as nn
import wandb
from training.trainfuncs import EarlyStoppingCallback
from training.wandb import train_with_cv

from training.models.ECG_CNN import ECG_CNN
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

    # This could also be saved in a JSON/YAML file
    sweep_config = {
        "method": "bayes",
        "metric": {
            "name": "val_loss",
            "goal": "minimize"
        },
        "parameters": {
            # --- Optimisation du learning rate ---
            "lr": {
                "distribution": "log_uniform_values",
                "min": 1e-6,
                "max": 5e-4
            },
            # --- Taille de batch ---
            "batch_size": {
                "values": [8, 16, 32, 64]
            },
            # --- Optimizer ---
            "optimizer": {
                "values": ["adam", "adamw", "rmsprop"]
            },
            # --- Regularisation L2 ---
            "weight_decay": {
                "distribution": "log_uniform_values",
                "min": 1e-7,
                "max": 1e-3
            },
            # --- Dropout du modèle ---
            "dropout": {
                "values": [0.2, 0.3, 0.4, 0.5, 0.6]
            },
            # --- Epochs 
            "epochs": {"value": 80},

            "project_name": {"value": "test-cv-sweep_ECG_CNN"}
        }

    }

    project_name = "test-cv-sweep_ECG_CNN"

    # Create a sweep
    sweep_id = wandb.sweep(sweep_config, project=project_name)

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