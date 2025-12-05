import torch
import torch.nn as nn
import torch.optim as optim
import sys, os
import wandb
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from training.wandb import train_with_cv
from training.Models.HuBERT import make_hubert_ecg

if __name__ == "__main__":
    torch.manual_seed(42)

    # Add project root to path
    project_root = os.path.abspath(os.path.join(os.getcwd(), '.'))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # ------------------------
    # Lecture des données
    # ------------------------
    X_train_df = pd.read_csv('data/task3_train_patient.csv')
    X_val_df   = pd.read_csv('data/task3_val_patient.csv')
    X_test_df  = pd.read_csv('data/task3_test_patient.csv')

    # Encode labels
    label_encoder = LabelEncoder()
    label_encoder.fit(pd.concat([X_train_df['class'], X_val_df['class'], X_test_df['class']]))

    y_train = label_encoder.transform(X_train_df['class'])
    y_val   = label_encoder.transform(X_val_df['class'])
    y_test  = label_encoder.transform(X_test_df['class'])

    # Drop colonnes inutiles
    drop_cols = ['class','patient_id','patient_original_id','sex','age','height','weight','treatment','value','split']
    X_train_df = X_train_df.drop(columns=drop_cols)
    X_val_df   = X_val_df.drop(columns=drop_cols)
    X_test_df  = X_test_df.drop(columns=drop_cols)

    # Convertir en tensors
    X_train_t = torch.tensor(X_train_df.values, dtype=torch.float32).unsqueeze(1)
    X_val_t   = torch.tensor(X_val_df.values, dtype=torch.float32).unsqueeze(1)
    X_test_t  = torch.tensor(X_test_df.values, dtype=torch.float32).unsqueeze(1)

    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t   = torch.tensor(y_val, dtype=torch.long)
    y_test_t  = torch.tensor(y_test, dtype=torch.long)

    # ------------------------
    # Training setup
    # ------------------------
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    # ------------------------
    # Sweep config
    # ------------------------
    sweep_config = {
        "method": "bayes",
        "metric": {"name": "valid_loss", "goal": "minimize"},
        "parameters": {
            "lr": {"distribution": "log_uniform_values", "min": 1e-5, "max": 1e-2},
            "batch_size": {"values": [8, 16, 32]},
            "epochs": {"values": [20]},
            "freeze_encoder": {"values": [True, False]},
            "model_name": {"values": ["Edoardo-BS/hubert-ecg-base",
                                      "Edoardo-BS/hubert-ecg-large",
                                      "Edoardo-BS/hubert-ecg-small"]},
            "k_folds": {"value": 5},
            "groups": {"value": "none"},
            "stratified": {"value": True},
            "model_params": {"value": {}}
        }
    }

    project_name = "hubert_ecg_fine_tuning"

    # ------------------------
    # Créer le sweep
    # ------------------------
    sweep_id = wandb.sweep(sweep_config, project=project_name)

    # ------------------------
    # Fonction wrapper pour le sweep
    # ------------------------
    def train_wrapper():
        wandb.init(project=project_name)
        config = wandb.config

        # Optionnel : log des hyperparamètres testés au début
        wandb.log({
            "lr": config.lr,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "freeze_encoder": config.freeze_encoder,
            "model_name": config.model_name
        })

        # Appel de train_with_cv (ne pas modifier sa signature)
        train_with_cv(
            project_name,
            X_train_t, y_train_t,
            make_hubert_ecg,
            criterion=loss_fn,
            optimizer_class=optimizer_class,
            metric=metric_fn
        )

    # ------------------------
    # Lancer le sweep
    # ------------------------
    wandb.agent(sweep_id, function=train_wrapper, count=5)
