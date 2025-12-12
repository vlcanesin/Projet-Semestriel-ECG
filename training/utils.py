import torch
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os

def get_data_task3(type="ECG", datadir="data"):
    # Lecture des données
    if type.lower() == "ecg":
        X_train_df = pd.read_csv(os.path.join(datadir, 'task3_train_ECG.csv'))
        X_val_df   = pd.read_csv(os.path.join(datadir, 'task3_val_ECG.csv'))
        X_test_df  = pd.read_csv(os.path.join(datadir, 'task3_test_ECG.csv'))
    elif type.lower() == "patient":
        X_train_df = pd.read_csv(os.path.join(datadir, 'task3_train_patient.csv'))
        X_val_df   = pd.read_csv(os.path.join(datadir, 'task3_val_patient.csv'))
        X_test_df  = pd.read_csv(os.path.join(datadir, 'task3_test_patient.csv'))
    else:
        raise ValueError(f"Unknown dataset type: {type}")

    # Encode labels
    label_encoder = LabelEncoder()
    label_encoder.fit(pd.concat([X_train_df['class'], X_val_df['class'], X_test_df['class']]))

    y_train = label_encoder.transform(X_train_df['class'])
    y_val   = label_encoder.transform(X_val_df['class'])
    y_test  = label_encoder.transform(X_test_df['class'])

    if type.lower() == "patient":
        patients_train_t = torch.tensor(X_train_df["patient_id"].values, dtype=torch.int32)
        patients_val_t = torch.tensor(X_val_df["patient_id"].values, dtype=torch.int32)
        patients_test_t = torch.tensor(X_test_df["patient_id"].values, dtype=torch.int32)
        X_train_df.drop(columns=["patient_id"], inplace=True)

    # Drop colonnes inutiles
    if type.lower() == "ecg":
        drop_cols = ['patient_original_id', 'sex', 'age', 'height', 'weight', 'treatment', 'value', 'class']
    elif type.lower() == "patient":
        drop_cols = ['patient_original_id', 'sex', 'age', 'height', 'weight', 'treatment', 'value', 'class', 'split']
    X_train_df.drop(columns=drop_cols, inplace=True)
    X_val_df.drop(columns=drop_cols, inplace=True)
    X_test_df.drop(columns=drop_cols, inplace=True)

    # Convertir en tensors
    X_train_t = torch.tensor(X_train_df.values, dtype=torch.float32).unsqueeze(1)
    X_val_t   = torch.tensor(X_val_df.values, dtype=torch.float32).unsqueeze(1)
    X_test_t  = torch.tensor(X_test_df.values, dtype=torch.float32).unsqueeze(1)

    y_train_t = torch.tensor(y_train, dtype=torch.long)
    y_val_t   = torch.tensor(y_val, dtype=torch.long)
    y_test_t  = torch.tensor(y_test, dtype=torch.long)

    if type.lower() == "ecg":
        return (X_train_t, X_val_t, X_test_t), (y_train_t, y_val_t, y_test_t)    
    elif type.lower() == "patient":
        return (X_train_t, X_val_t, X_test_t), (y_train_t, y_val_t, y_test_t), (patients_train_t, patients_val_t, patients_test_t)