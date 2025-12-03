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
from training.Models.cnn import CNN


if __name__ == "__main__":
    torch.manual_seed(42)

    # Add project root to the path (resolve import issues)
    project_root = os.path.abspath(os.path.join(os.getcwd(), '.'))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # Données
    X_train_df = pd.read_csv('data/task3_train_patient.csv')
    X_val_df   = pd.read_csv('data/task3_val_patient.csv')
    X_test_df  = pd.read_csv('data/task3_test_patient.csv')

    print(X_test_df)

    # Séparer X et y
    label_encoder = LabelEncoder()
    label_encoder.fit(pd.concat([X_train_df['class'], X_val_df['class'], X_test_df['class']]))

    y_train = label_encoder.transform(X_train_df['class'])
    y_val   = label_encoder.transform(X_val_df['class'])
    y_test  = label_encoder.transform(X_test_df['class'])

    X_train_df = X_train_df.drop(columns=['class','patient_id', 'patient_original_id', 'sex','age','height','weight','treatment','value', 'split'])
    X_val_df   = X_val_df.drop(columns=['class','patient_id', 'patient_original_id','sex','age','height','weight','treatment','value', 'split'])
    X_test_df  = X_test_df.drop(columns=['class','patient_id', 'patient_original_id','sex','age','height','weight','treatment','value', 'split'])

    X_train_t = torch.tensor(X_train_df.values, dtype=torch.float32).unsqueeze(1)
    X_val_t   = torch.tensor(X_val_df.values, dtype=torch.float32).unsqueeze(1)
    X_test_t  = torch.tensor(X_test_df.values, dtype=torch.float32).unsqueeze(1)

    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t   = torch.tensor(y_val, dtype=torch.long)
    y_test_t  = torch.tensor(y_test, dtype=torch.long)

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam

    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    # This could also be saved in a JSON/YAML file
    sweep_config = {
    "method": "bayes",
    "metric": {"name": "val_loss", "goal": "minimize"},
    "parameters": {

        # Learning rate
        "lr": {
            "distribution": "log_uniform_values",
            "min": 5e-5,
            "max": 2e-3
        },

        # Batch sizes efficaces en pratique pour CNN 1D
        "batch_size": {"values": [16, 32, 64]},

        # Regularisation
        "weight_decay": {
            "distribution": "log_uniform_values",
            "min": 1e-6,
            "max": 1e-3
        },

        # Dropout raisonnable (CNN peu profond → éviter 0.6)
        "dropout": {"values": [0.2, 0.3, 0.4, 0.5]},

        # Early stopping 
        "early_patience": {"values": [6, 8, 10, 12]},
        "early_min_delta": {
            "distribution": "log_uniform_values",
            "min": 1e-4,
            "max": 5e-3
        },

        # Epochs 
        "epochs": {"value": 50},

        "project_name": {"value": "test-cv-sweep-cnn"}
    }
}



    project_name = "test-cv-sweep_cnn"

    # Create a sweep
    sweep_id = wandb.sweep(sweep_config, project=project_name)

    # Launch agent
    wandb.agent(sweep_id, function=lambda: train(project_name, X_train_t, y_train_t, X_val_t, y_val_t, CNN, loss_fn, optimizer_class, metric_fn, [EarlyStoppingCallback(patience=wandb.config.early_patience,min_delta=wandb.config.early_min_delta)]), count=30)