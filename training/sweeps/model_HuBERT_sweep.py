import torch
import torch.nn as nn
import torch.optim as optim
import wandb
import yaml

from training.wandb import train_with_cv
from training.models.HuBERT import make_hubert_ecg
from training.utils import get_data_task3

if __name__ == "__main__":
    torch.manual_seed(42)

    X, y, groups = get_data_task3(type="patient")
    X = torch.cat(X[:1], dim=0)             # concatenate train and validation
    y = torch.cat(y[:1], dim=0)             # concatenate train and validation
    groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

    # ------------------------
    # Training setup
    # ------------------------
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "hubert_ecg_fine_tuning"

    # ------------------------
    # Créer le sweep
    # ------------------------
    yaml_path = "./training/sweeps/yaml/hubert_ecg.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    # ------------------------
    # Fonction wrapper pour le sweep
    # ------------------------
    def train_wrapper():
        wandb.init(project=project_name)
        config = wandb.config

        # Optionnel : log des hyperparamètres testés au début
        wandb.log({
            "lr": config.optimizer_params["lr"],
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "freeze_encoder": config.model_params["freeze_encoder"],
            "model_name": config.model_params["model_name"]
        })

        # Appel de train_with_cv (ne pas modifier sa signature)
        train_with_cv(
            project_name,
            X, y,
            make_hubert_ecg,
            criterion=loss_fn,
            optimizer_class=optimizer_class,
            metric=metric_fn,
            groups=groups
        )

    # ------------------------
    # Lancer le sweep
    # ------------------------
    wandb.agent(sweep_id, function=train_wrapper, count=5)
