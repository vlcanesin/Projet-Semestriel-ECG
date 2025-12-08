import torch
import torch.nn as nn
import torch.optim as optim
import sys, os
import wandb
from training.trainfuncs import EarlyStoppingCallback
from training.wandb import train_with_cv, train
from training.tests.utils import make_regression_model
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from training.Models.CNN_att_gru_task5 import ECG_att
import yaml

if __name__ == "__main__":
    torch.manual_seed(42)

    # Données
    X_train_df = pd.read_csv('data/task3_train_patient.csv')
    X_val_df   = pd.read_csv('data/task3_val_patient.csv')
    X_test_df  = pd.read_csv('data/task3_test_patient.csv')

    # Séparer X et y
    label_encoder = LabelEncoder()
    label_encoder.fit(pd.concat([X_train_df['class'], X_val_df['class'], X_test_df['class']]))

    y_train = label_encoder.transform(X_train_df['class'])
    y_val   = label_encoder.transform(X_val_df['class'])

    X_train_df = X_train_df.drop(columns=['class','patient_id', 'patient_original_id', 'sex','age','height','weight','treatment','value', 'split'])
    X_val_df   = X_val_df.drop(columns=['class','patient_id', 'patient_original_id','sex','age','height','weight','treatment','value', 'split'])

    X_train_t = torch.tensor(X_train_df.values, dtype=torch.float32).unsqueeze(1)
    X_val_t   = torch.tensor(X_val_df.values, dtype=torch.float32).unsqueeze(1)

    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t   = torch.tensor(y_val, dtype=torch.long)

    X = torch.cat((X_train_t, X_val_t), dim=0)
    y = torch.cat((y_train_t, y_val_t), dim=0)

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "sweep-CNN-att-crossval"
    yaml_path = "./training/sweeps/cnn_att.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    # Launch agent
    wandb.agent(
        sweep_id, 
        function=lambda: train_with_cv(
            project_name, X, y, 
            ECG_att, loss_fn, optimizer_class, metric_fn, 
            # [EarlyStoppingCallback(patience=10, min_delta=0.001)]
            None
        ), 
        count=30
    )