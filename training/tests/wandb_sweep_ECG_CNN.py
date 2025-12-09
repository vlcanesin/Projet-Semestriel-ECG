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
from training.Models.ECG_CNN import ECG_CNN
import yaml


if __name__ == "__main__":
    torch.manual_seed(42)

    # Add project root to the path (resolve import issues)
    project_root = os.path.abspath(os.path.join(os.getcwd(), '.'))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Get data (task 3)
    train = pd.read_csv("./data/task3_train_ECG.csv")
    valid = pd.read_csv("./data/task3_val_ECG.csv")

    X_train, y_train = train.iloc[:, 7:5007].to_numpy(), (train.iloc[:, 5007] == "treatemet").to_numpy()
    X_valid, y_valid = valid.iloc[:, 7:5007].to_numpy(), (valid.iloc[:, 5007] == "treatemet").to_numpy()

    X_train, y_train = torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)
    X_valid, y_valid = torch.tensor(X_valid, dtype=torch.float32), torch.tensor(y_valid, dtype=torch.long)

    X_train, X_valid = X_train.unsqueeze(1), X_valid.unsqueeze(1)
    X = torch.cat((X_train, X_valid), dim=0)
    y = torch.cat((y_train, y_valid), dim=0)


    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()



    project_name = "test-cv-sweep_ECG_CNN_crosval"
    yaml_path = "./training/sweeps/ecg_cnn.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)
    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)
    wandb.agent(sweep_id, function=lambda: train_with_cv(project_name, X, y, ECG_CNN, loss_fn, optimizer_class, metric_fn,None), count=30)