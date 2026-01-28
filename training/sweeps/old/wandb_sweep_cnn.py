import torch
import torch.nn as nn
import wandb
from training.trainfuncs import EarlyStoppingCallback
from training.wandb import train_with_cv
import yaml

from training.models.cnn import CNN
from training.utils import get_data_task3

if __name__ == "__main__":
    torch.manual_seed(42)

    # Données
    X, y, groups = get_data_task3(type="patient")
    X = torch.cat(X[:1], dim=0)             # concatenate train and validation
    y = torch.cat(y[:1], dim=0)             # concatenate train and validation
    groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

    # Il faut configurer le modèle pour qu'il accepte le dropout comme paramètre

    # sweep_config = {
    #     "method": "bayes",
    #     "metric": {"name": "val_loss", "goal": "minimize"},
    #     "parameters": {
    #         # Learning rate
    #         "lr": {
    #             "distribution": "log_uniform_values",
    #             "min": 5e-5,
    #             "max": 2e-3
    #         },

    #         # Batch sizes efficaces en pratique pour CNN 1D
    #         "batch_size": {"values": [16, 32, 64]},

    #         # Regularisation
    #         "weight_decay": {
    #             "distribution": "log_uniform_values",
    #             "min": 1e-6,
    #             "max": 1e-3
    #         },

    #         # Dropout raisonnable (CNN peu profond → éviter 0.6)
    #         "dropout": {"values": [0.2, 0.3, 0.4, 0.5]},

    #         # Epochs 
    #         "epochs": {"value": 50}
    #     }
    # }

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "test-cv-sweep_cnn"
    yaml_path = "./training/sweeps/yaml/cnn.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    # Launch agent
    wandb.agent(
        sweep_id, 
        function=lambda: train_with_cv(
            project_name, X, y, 
            CNN, loss_fn, optimizer_class, metric_fn, 
            [EarlyStoppingCallback(patience=8, min_delta=0.001)],
            groups=groups
        ), 
        count=30
    )