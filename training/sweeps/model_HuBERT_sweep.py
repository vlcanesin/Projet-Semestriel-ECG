import torch
import torch.nn as nn
import torch.optim as optim
import wandb
import yaml

from training.trainfuncs import EarlyStoppingCallback, ReduceLROnPlateauCallback
from training.dataset import AugmentedDataset
from training.augmentation import AddNoise, TimeShift, MagWarping

from training.wandb import train_with_cv, train
from training.models.HuBERT import make_hubert_ecg
from training.utils import get_data_task3
from utils.seed import set_seed

if __name__ == "__main__":
    set_seed(42)

    # CROSS VALIDATION
    # X, y, groups = get_data_task3(type="patient")
    # X = torch.cat(X[:1], dim=0)             # concatenate train and validation
    # y = torch.cat(y[:1], dim=0)             # concatenate train and validation
    # groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

    X, y, _ = get_data_task3(type="patient")
    X_train, X_valid, X_test = X
    y_train, y_valid, y_test = y

    # ------------------------
    # Training setup
    # ------------------------
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "hubert-ecg-eval-on-test"

    # ------------------------
    # Créer le sweep
    # ------------------------
    yaml_path = "./training/sweeps/yaml/hubert_ecg_best.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    # ------------------------
    # Fonction wrapper pour le sweep
    # ------------------------
    # def train_wrapper():
    #     wandb.init(project=project_name)
    #     config = wandb.config

    #     # Optionnel : log des hyperparamètres testés au début
    #     wandb.log({
    #         "lr": config.optimizer_params["lr"],
    #         "batch_size": config.batch_size,
    #         "epochs": config.epochs,
    #         "freeze_encoder": config.model_params["freeze_encoder"],
    #         "model_name": config.model_params["model_name"]
    #     })

    #     # Appel de train_with_cv (ne pas modifier sa signature)
    #     train_with_cv(
    #         project_name,
    #         X, y,
    #         make_hubert_ecg,
    #         criterion=loss_fn,
    #         optimizer_class=optimizer_class,
    #         metric=metric_fn,
    #         groups=groups
    #     )

    # ------------------------
    # Lancer le sweep
    # ------------------------
    # wandb.agent(
    #     sweep_id, 
    #     function=lambda: train_with_cv(
    #         project_name, X, y, make_hubert_ecg, 
    #         loss_fn, optimizer_class, metric_fn,
    #         AugmentedDataset, 
    #         {
    #             "p": 1.0,
    #             "augmentations": [
    #                 AddNoise(noise_level=0.03, prob=0.175),   # 0.1 -> 0.03
    #                 TimeShift(max_shift=500, prob=0.06),
    #                 MagWarping(n_knots=12, sigma=0.2, prob=0.13)
    #             ]
    #         },
    #         [EarlyStoppingCallback(patience=10, min_delta=0)],
    #         groups=groups
    #     ), 
    #     count=30
    # )

    wandb.agent(
        sweep_id, 
        function=lambda: train(
            project_name, X_train, y_train, X_valid, y_valid, make_hubert_ecg, 
            loss_fn, optimizer_class, metric_fn,
            # AugmentedDataset, 
            # {
            #     "p": 1.0,
            #     "augmentations": [
            #         AddNoise(noise_level=0.03, prob=0.175),   # 0.1 -> 0.03
            #         TimeShift(max_shift=500, prob=0.06),
            #         MagWarping(n_knots=12, sigma=0.2, prob=0.13)
            #     ]
            # },
            callbacks=[
                EarlyStoppingCallback(patience=20, min_delta=0.0),
                # ReduceLROnPlateauCallback(patience=10, factor=0.3)
            ],
            X_test_t=X_test, y_test_t=y_test
        ), 
        count=30
    )