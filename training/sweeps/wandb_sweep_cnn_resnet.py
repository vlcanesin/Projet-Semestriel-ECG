import torch
import torch.nn as nn
import wandb
import yaml

from training.models.cnn_resnet import CNN_Res
from training.trainfuncs import EarlyStoppingCallback
from training.wandb import train_with_cv
from training.utils import get_data_task3

if __name__ == "__main__":
    torch.manual_seed(42)

    # Données
    X, y, groups = get_data_task3(type="patient")
    X = torch.cat(X[:1], dim=0)             # concatenate train and validation
    y = torch.cat(y[:1], dim=0)             # concatenate train and validation
    groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "test-cv-sweep_CNN_resnet_p"
    yaml_path = "./training/sweeps/yaml/cnn_resnet.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    # Il manque l'adequation du sweep pour prendre en compte la focal loss et du modèle pour le dropout

    # sweep_config = {
    # "method": "bayes",
    # "metric": {
    #     "name": "val_loss",
    #     "goal": "minimize"
    # },
    # "parameters": {
    #     "optimizer": {"values": ["adam", "adamw", "sgd"]},
    #     "lr": {"distribution": "log_uniform_values", "min": 1e-5, "max": 2e-3},
    #     "weight_decay": {"distribution": "log_uniform_values", "min": 1e-6, "max": 5e-3},
    #     "batch_size": {"values": [8, 16, 32]},
    #     "dropout": {"values": [0.2, 0.3, 0.4, 0.5]},
    #     "use_focal": {"values": [True, False]},
    #     "focal_alpha": {"distribution": "uniform","min": 0.25,"max": 1.0},
    #     "focal_gamma": {"values": [1, 2, 3, 4]},
    #     "epochs": {"value": 20},
    #     }
    # }   

    # Launch agent
    wandb.agent(
        sweep_id, 
        function=lambda: train_with_cv(
            project_name, X, y, 
            CNN_Res, loss_fn, optimizer_class, metric_fn, 
            #[EarlyStoppingCallback(patience=10, min_delta=0.001)],
            groups=groups
        ), 
        count=30
    )