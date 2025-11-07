import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold
import numpy as np
from tqdm import tqdm

class Normalizer():
    def __init__(self, data):
        self.mean = torch.mean(data)
        self.std = torch.std(data)

    def fit(self, new_data):
        self.mean = torch.mean(new_data)
        self.std = torch.std(new_data)

    def transform(self, other_data):
        other_data = (other_data - self.mean) / self.std
        return other_data

def train_validation(model, X_train, y_train, X_valid, y_valid, batch_size=32, epochs=20,
                     criterion=None, optimizer=None, metric=None, device=None, verbose=False):
    """
    Train and validate a Pytorch model given a dataset split.

    Parameters
    ----------
    model_class : torch.nn.Module class
        The model class to instantiate for each fold (not an instance).
    X_train, y_train : torch.Tensor
        Input features and labels of the training set
    X_valid, y_valid : torch.Tensor
        Input features and labels of the validation set
    batch_size : int
        Batch size for DataLoader.
    epochs : int
        Number of training epochs per fold.
    criterion : callable
        Loss function.
    optimizer : torch.optim.Optimizer
        Optimizer instance.
    metric : callable
        Metric function (e.g. accuracy).
    device : str or torch.device
        Device ('cuda' or 'cpu').
    verbose : bool
        Print progress for each fold.

    Returns
    -------
    dict
        A dictionary with lists of loss histories.
    """

    device = torch.device(device) if torch.cuda.is_available() else torch.device("cpu")

    model.to(device)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_valid, y_valid = X_valid.to(device), y_valid.to(device)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(TensorDataset(X_valid, y_valid), batch_size=batch_size, shuffle=False)

    history = {'train_loss': [], 'valid_loss': [], 'train_score': [], 'valid_score': [], 'train_preds': [], 'valid_preds': []}

    for epoch in range(epochs):
        # ---------- Training ----------
        model.train()
        train_loss = 0.0
        train_score = 0.0

        for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            score = metric(preds, y_batch)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            # normalize for metrics such as the accuracy
            train_score += score.item() * (X_batch.shape[0] / X_train.shape[0])  

        # ---------- Validation ----------
        model.eval()
        valid_loss = 0.0
        valid_score = 0.0
        with torch.no_grad():
            for X_batch, y_batch in valid_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                score = metric(preds, y_batch)

                valid_loss += loss.item()
                # normalize for metrics such as the accuracy
                valid_score += score.item() * (X_batch.shape[0] / X_valid.shape[0])  

        # ---------- Logging ----------
        history['train_loss'].append(train_loss)
        history['train_score'].append(train_score)
        history['valid_loss'].append(valid_loss)
        history['valid_score'].append(valid_score)

        if verbose:
            print(f"Epoch {epoch+1:03}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Score: {train_score:.4f} | "
                f"Valid Loss: {valid_loss:.4f} | Valid Score: {valid_score:.4f}")

    return history

def cross_validate(X, y, model_class, model_params=None, k=5, groups=None, stratified=False, batch_size=32, epochs=20,
                   criterion=None, optimizer_class=None, optimizer_params=None,
                   metric=None, device=None, verbose=False):
    """
    Perform k-fold cross-validation for a PyTorch model.

    Parameters
    ----------
    model_class : torch.nn.Module class
        The model class to instantiate for each fold (not an instance).
    model_params: dict
        Parameters to pass when initializing the model.
    X, y : torch.Tensor
        Input features and labels.
    k : int
        Number of folds for cross-validation.
    groups : list
        List of groups that each sample belongs to.
        If groups provided, samples sharing the same group ID will always be assigned
        to the same fold (either training or validation).
    stratified : bool
        Whether to use StratifiedKFold (for classification).
    batch_size : int
        Batch size for DataLoader.
    epochs : int
        Number of training epochs per fold.
    criterion : callable
        Loss function.
    optimizer_class : torch.optim.Optimizer
        Optimizer class (not instance).
    optimizer_params : dict
        Parameters to pass when initializing the optimizer.
    metric : callable
        Metric function (e.g. accuracy).
    device : str or torch.device
        Device ('cuda' or 'cpu').
    verbose : bool
        Print progress for each fold.

    Returns
    -------
    dict
        A dictionary with lists of fold-wise histories.
    """
    device = torch.device(device) if torch.cuda.is_available() else torch.device("cpu")

    if stratified:
        if groups is not None:
            kf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=42)
        else:
            kf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
    else:
        if groups is not None:
            kf = GroupKFold(n_splits=k, shuffle=True, random_state=42)
        else:
            kf = KFold(n_splits=k, shuffle=True, random_state=42)

    histories = []
    splits = kf.split(X, y if stratified else None, groups if groups is not None else None)

    for fold, (train_idx, valid_idx) in enumerate(splits, 1):
        if verbose:
            print(f"\n=== Fold {fold}/{k} ===")

        # Split tensors
        X_train, y_train = X[train_idx], y[train_idx]
        X_valid, y_valid = X[valid_idx], y[valid_idx]

        norm = Normalizer(X_train)
        X_train = norm.transform(X_train)
        X_valid = norm.transform(X_valid)

        # Initialize new model and optimizer
        model = model_class(**(model_params or {})).to(device)
        optimizer = optimizer_class(model.parameters(), **(optimizer_params or {}))

        # Training loop per fold
        history = train_validation(
            model, X_train, y_train, X_valid, y_valid, batch_size=batch_size, epochs=epochs,
            criterion=criterion, optimizer=optimizer, metric=metric, device=device, verbose=verbose
        )
        histories.append(history)

    # Aggregate results across folds
    summary = {
        'train_loss': np.mean([h['train_loss'][-1] for h in histories]),
        'valid_loss': np.mean([h['valid_loss'][-1] for h in histories]),
        'train_score': np.mean([h['train_score'][-1] for h in histories]),
        'valid_score': np.mean([h['valid_score'][-1] for h in histories]),
    }

    if verbose:
        print("\n=== Cross-validation summary ===")
        print({k: round(v, 4) for k, v in summary.items()})

    return histories, summary
