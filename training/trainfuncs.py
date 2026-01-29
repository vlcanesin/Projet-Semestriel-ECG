import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold
import numpy as np
from tqdm import tqdm
from abc import ABC
import copy

from utils.metrics import compute_classification_metrics

def normalize_ecg_data(data: torch.Tensor) -> torch.Tensor :
    """ Normalizes ECG data in the format (n_ECGs, n_channels, ECG_data) sample by sample """
    return (data - data.mean(dim=-1, keepdim=True)) / data.std(dim=-1, keepdim=True)

class Callback(ABC):
    def reset_state(self):
        raise NotImplementedError

class EarlyStoppingCallback(Callback):
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False
        self.best_state_dict = None

    def reset_state(self):
        self.best_loss = float('inf')
        self.counter = 0
        self.early_stop = False

    def __call__(self, current_loss, model):
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.best_state_dict = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True


class ReduceLROnPlateauCallback:
    def __init__(self, optimizer=None, mode='min', factor=0.1, patience=10, threshold=1e-4, threshold_mode='rel', cooldown=0, min_lr=0, eps=1e-8):
        """
        A callable wrapper around torch.optim.lr_scheduler.ReduceLROnPlateau.
        """
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.threshold_mode = threshold_mode
        self.cooldown = cooldown
        self.min_lr = min_lr
        self.eps = eps
        
        if optimizer is not None:
            self.set_optimizer(optimizer)

    def set_optimizer(self, optimizer):
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=self.mode, factor=self.factor, patience=self.patience,
            threshold=self.threshold, threshold_mode=self.threshold_mode, 
            cooldown=self.cooldown, min_lr=self.min_lr, eps=self.eps
        )

    def __call__(self, metric_value):
        """
        Makes the scheduler callable, so you can use it like:
            scheduler_callback(val_loss)
        """
        self.scheduler.step(metric_value)

    def get_lr(self):
        """Returns the current learning rates."""
        return [group['lr'] for group in self.scheduler.optimizer.param_groups]


def train_validation(model, X_train, y_train, X_valid, y_valid, dataset_class=None, dataset_params=None, 
                     batch_size=32, epochs=20, criterion=None, optimizer=None, metric=None, normalize_per_sample=True, 
                     callbacks=None, device=None, verbose=False):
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
    dataset_class : torch.utils.data.Dataset
        Dataset class defining how the data is loaded (useful for augmentations)
    dataset_params : dict
        Parameters to use when instantiating the dataset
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
    normalize_per_sample : bool
        Whether to normalize the input features.
    callbacks : list of callables
        List of callback functions to call at the end of each epoch.
    device : str or torch.device
        Device ('cuda' or 'cpu').
    verbose : bool
        Print progress for each fold.

    Returns
    -------
    dict
        A dictionary with lists of loss histories.
    """

    # ---------- Helper functions ----------
    def apply_callbacks(valid_loss):
        """Apply callbacks and return True if training should stop."""
        if not callbacks:
            return False

        stop = False
        for cb in callbacks:
            if isinstance(cb, EarlyStoppingCallback):
                cb(valid_loss, model)
                if cb.early_stop:
                    stop = True
            elif isinstance(cb, ReduceLROnPlateauCallback):
                cb(valid_loss)

        return stop

    def restore_best_model():
        """Restore the best model saved by EarlyStoppingCallback (if any)."""
        if not callbacks:
            return
        for cb in callbacks:
            if isinstance(cb, EarlyStoppingCallback) and cb.best_state_dict is not None:
                model.load_state_dict(cb.best_state_dict)
                if verbose:
                    print("Loaded best model (smallest valid_loss).")

    model.to(device)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_valid, y_valid = X_valid.to(device), y_valid.to(device)

    if normalize_per_sample:
        if verbose:
            print("Normalizing data...")
        X_train = normalize_ecg_data(X_train)
        X_valid = normalize_ecg_data(X_valid)

    if dataset_class is None:
        dataset_class = TensorDataset

    train_loader = DataLoader(dataset_class(X_train, y_train, **(dataset_params or {})), batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(TensorDataset(X_valid, y_valid), batch_size=batch_size, shuffle=False)

    history = {'train_loss': [], 'valid_loss': [], 'train_score': [], 'valid_score': [], 'train_preds': [], 'valid_preds': [],'train_metrics': [],'valid_metrics': [],}
    if callbacks:
        for callback in callbacks:
            # Track learning rate history if ReduceLROnPlateauCallback is used
            if isinstance(callback, ReduceLROnPlateauCallback):
                history['lr'] = []

    # Get model output dimension for storing predictions
    output_dim = model(X_train[:1]).shape[1]

    for epoch in range(epochs):
        # ---------- Training ----------
        model.train()
        train_loss = 0.0
        train_score = 0.0
        train_preds_epoch = torch.empty((0, output_dim), device='cpu')
        train_targets_epoch = torch.empty((0,), dtype=torch.long)

        for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            score = metric(preds, y_batch)

            loss.backward()
            optimizer.step()

            # normalize to enable comparison between training and validation metrics
            train_loss += loss.item() * X_batch.size(0)
            train_score += score.item() * X_batch.size(0)
            train_preds_epoch = torch.cat((train_preds_epoch, preds.detach().cpu()), dim=0)
            train_targets_epoch = torch.cat((train_targets_epoch, y_batch.detach().cpu()), dim=0)

        train_loss /= len(train_loader.dataset)
        train_score /= len(train_loader.dataset)

        # ---------- Validation ----------
        model.eval()
        valid_loss = 0.0
        valid_score = 0.0
        valid_preds_epoch = torch.empty((0, output_dim), device='cpu')
        valid_targets_epoch = torch.empty((0,), dtype=torch.long)

        with torch.no_grad():
            for X_batch, y_batch in valid_loader:
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                score = metric(preds, y_batch)

                # normalize to enable comparison between training and validation metrics
                valid_loss += loss.item() * X_batch.size(0)
                valid_score += score.item() * X_batch.size(0) 
                valid_preds_epoch = torch.cat((valid_preds_epoch, preds.detach().cpu()), dim=0)
                valid_targets_epoch = torch.cat((valid_targets_epoch, y_batch.detach().cpu()), dim=0)

        valid_loss /= len(valid_loader.dataset)
        valid_score /= len(valid_loader.dataset)

        train_metrics = compute_classification_metrics(train_preds_epoch, train_targets_epoch)
        valid_metrics = compute_classification_metrics(valid_preds_epoch, valid_targets_epoch)

        # ---------- Logging ----------
        history['train_loss'].append(train_loss)
        history['train_score'].append(train_score)
        history['valid_loss'].append(valid_loss)
        history['valid_score'].append(valid_score)
        history['train_preds'].append(train_preds_epoch)
        history['valid_preds'].append(valid_preds_epoch)
        history['train_metrics'].append(train_metrics)
        history['valid_metrics'].append(valid_metrics)

        if callbacks:
            for callback in callbacks:
                if isinstance(callback, ReduceLROnPlateauCallback):
                    history['lr'].append(callback.get_lr())

        if verbose:
            msg = f"Epoch {epoch+1:03}/{epochs} | "
            msg += f"Train Loss: {train_loss:.4f} | Train Score: {train_score:.4f} | "
            msg += f"Valid Loss: {valid_loss:.4f} | Valid Score: {valid_score:.4f}"

            for k, v in valid_metrics.items():
                msg += f" | {k}: {v:.3f}"

            if callbacks:
                for callback in callbacks:
                    if isinstance(callback, EarlyStoppingCallback):
                        msg += f" | ES Counter: {callback.counter}"
                    if isinstance(callback, ReduceLROnPlateauCallback):
                        msg += f" | LR: {callback.get_lr()}"

            print(msg)

        # ---------- Callbacks ----------
        if apply_callbacks(valid_loss):
            if verbose:
                print("Early stopping triggered.")
            restore_best_model()
            return history

    restore_best_model()
    return history

def cross_validate(X, y, model_class, model_params=None, k=5, groups=None, stratified=True, dataset_class=None, dataset_params=None,
                   batch_size=32, epochs=20, criterion=None, optimizer_class=None, optimizer_params=None, metric=None, 
                   callbacks=None, device=None, verbose=False):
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
        When provided, samples sharing the same group ID will always be assigned
        to the same fold (either training or validation).
    stratified : bool
        Whether to use StratifiedKFold (for classification).
    dataset_class : torch.utils.data.Dataset
        Dataset class defining how the data is loaded (useful for augmentations).
    dataset_params : dict
        Parameters to use when instantiating the dataset.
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
    callbacks : list of callables
        List of callback functions to call at the end of each epoch.
    device : str or torch.device
        Device ('cuda' or 'cpu').
    verbose : bool
        Print progress for each fold.

    Returns
    -------
    dict
        A dictionary with lists of fold-wise histories.
    """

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

        # Initialize new model and optimizer
        model = model_class(**(model_params or {})).to(device)
        optimizer = optimizer_class(model.parameters(), **(optimizer_params or {}))

        # Training loop per fold
        history = train_validation(
            model, X_train, y_train, X_valid, y_valid, dataset_class=dataset_class, dataset_params=dataset_params, 
            batch_size=batch_size, epochs=epochs, criterion=criterion, optimizer=optimizer, metric=metric, normalize_per_sample=True, 
            callbacks=callbacks, device=device, verbose=verbose
        )
        histories.append(history)

        if callbacks is not None:
            for callback in callbacks:
                callback.reset_state()

    # Aggregate results across folds (assuming early stopping)
    summary = {
        'train_loss': np.mean([np.min(h['train_loss']) for h in histories]),
        'valid_loss': np.mean([np.min(h['valid_loss']) for h in histories]),
        'train_score': np.mean([np.max(h['train_score']) for h in histories]),
        'valid_score': np.mean([np.max(h['valid_score']) for h in histories]),
    }

    if verbose:
        print("\n=== Cross-validation summary ===")
        print({k: round(v, 4) for k, v in summary.items()})

    return histories, summary


def evaluate(model, X, y, batch_size=32, normalize_per_sample=True, device=None, verbose=False):
    """
    Evaluates a trained model on a given dataset.
    
    Parameters
    ----------
    model : torch.nn.Module
        The trained model to evaluate.
    X, y : torch.Tensor
        Input features and labels.
    batch_size : int
        Batch size for DataLoader.
    normalize_per_sample : bool
        Whether to normalize the input features.
    device : str or torch.device
        Device ('cuda' or 'cpu').
    verbose : bool
        Print progress.
    """

    model.to(device)
    X, y = X.to(device), y.to(device)

    if normalize_per_sample:
        if verbose:
            print("Normalizing data...")
        X = normalize_ecg_data(X)

    data_loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=False)
    model.eval()
    all_preds = torch.empty((0, model(X[:1]).shape[1]), device='cpu')
    all_targets = torch.empty((0,), dtype=torch.long)

    with torch.no_grad():
        for X_batch, y_batch in tqdm(data_loader, desc="Evaluating"):
            preds = model(X_batch)
            all_preds = torch.cat((all_preds, preds.detach().cpu()), dim=0)
            all_targets = torch.cat((all_targets, y_batch.detach().cpu()), dim=0)
    
    metrics = compute_classification_metrics(all_preds, all_targets)

    if verbose:
        print("Evaluation metrics:")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")

    return metrics