import wandb
import torch
import numpy as np
from training.trainfuncs import (
    train_validation, cross_validate, evaluate,
    ReduceLROnPlateauCallback
)

def pad_right(seqs):
    """Right-pad sequences with last value."""
    max_len = max(len(s) for s in seqs)
    padded = np.array([
        s + [s[-1]] * (max_len - len(s)) for s in seqs
    ])
    return padded


def pad_nan(seqs):
    """Pad sequences with NaN."""
    max_len = max(len(s) for s in seqs)
    arr = np.full((len(seqs), max_len), np.nan)
    for i, s in enumerate(seqs):
        arr[i, :len(s)] = s
    return arr


def aggregate_histories(histories, keys):
    """Compute padded + nan-padded averages and active folds."""
    results = {}

    for key in keys:
        seqs = [h[key] for h in histories]

        right = pad_right(seqs)
        nan = pad_nan(seqs)

        results[key] = {
            "right_mean": right.mean(axis=0),
            "nan_mean": np.nanmean(nan, axis=0),
            "active_folds": np.sum(~np.isnan(nan), axis=0)
        }

    return results

def train_with_cv(project_name, X, y, 
                  model_class, criterion, optimizer_class, metric, 
                  dataset_class=None, dataset_params=None, callbacks=None, groups=None):
    # Initialize W&B run
    wandb.init(project=project_name)

    config = wandb.config  # access hyperparameters

    # Run cross-validation
    histories, summary = cross_validate(
        X, y, model_class,
        model_params=config.model_params,
        k=config.k_folds,
        groups=groups,
        stratified=config.stratified,
        dataset_class=dataset_class,
        dataset_params=dataset_params,
        batch_size=config.batch_size,
        epochs=config.epochs,
        criterion=criterion,
        optimizer_class=optimizer_class,
        optimizer_params=config.optimizer_params,
        metric=metric,
        device="cuda" if torch.cuda.is_available() else "cpu",
        verbose=False,
        callbacks=callbacks
    )

    # ------------------------------------------------------------------
    # Scalar time-series metrics (loss / score)
    # ------------------------------------------------------------------

    scalar_keys = [
        "train_loss", "valid_loss",
        "train_score", "valid_score"
    ]

    scalar_metrics = aggregate_histories(histories, scalar_keys)

    max_epochs = max(
        len(h["train_loss"]) for h in histories
    )

    # ------------------------------------------------------------------
    # Dict-based metrics (accuracy, f1, etc.)
    # ------------------------------------------------------------------

    metric_names = histories[0]["train_metrics"][0].keys()

    dict_metrics = {}
    for split in ["train", "valid"]:
        for m in metric_names:
            seqs = [
                [e[m] for e in h[f"{split}_metrics"]]
                for h in histories
            ]

            padded = pad_right(seqs)
            nan = pad_nan(seqs)

            dict_metrics[f"{split}/{m}"] = {
                "padded_mean": np.mean(padded, axis=0),
                "nan_mean": np.nanmean(nan, axis=0)
            }

    # ------------------------------------------------------------------
    # Unified logging loop
    # ------------------------------------------------------------------

    for epoch in range(max_epochs):
        log_dict = {"epoch": epoch}

        # Scalar metrics
        for key in scalar_keys:
            log_dict[f"padded/{key}"] = scalar_metrics[key]["right_mean"][epoch]
            log_dict[f"nan/{key}"] = scalar_metrics[key]["nan_mean"][epoch]
            log_dict[f"active_folds/{key}"] = scalar_metrics[key]["active_folds"][epoch]

        # Dict metrics
        for name, data in dict_metrics.items():
            if epoch < len(data["padded_mean"]):
                log_dict[f"padded/{name}"] = data["padded_mean"][epoch]
            if epoch < len(data["nan_mean"]):
                log_dict[f"nan/{name}"] = data["nan_mean"][epoch]

        wandb.log(log_dict, step=epoch)

    wandb.log({
        "train_loss_summary": summary["train_loss"],
        "valid_loss_summary": summary["valid_loss"],
        "train_score_summary": summary["train_score"],
        "valid_score_summary": summary["valid_score"],
    })


def train(project_name, X_train_t, y_train_t, X_val_t, y_val_t, 
          model_class, criterion, optimizer_class, metric, 
          dataset_class=None, dataset_params=None, callbacks=None,
          X_test_t=None, y_test_t=None):
    # Initialize W&B run
    wandb.init(project=project_name)

    config = wandb.config  # access hyperparameters

    model = model_class(**config.model_params)
    optimizer = optimizer_class(model.parameters(), **config.optimizer_params)

    if callbacks is not None:
        for cb in callbacks:
            if isinstance(cb, ReduceLROnPlateauCallback):
                cb.set_optimizer(optimizer)

    # Run cross-validation
    history = train_validation(model, 
        X_train_t, y_train_t, X_val_t, y_val_t,
        dataset_class=dataset_class, dataset_params=dataset_params,
        epochs=config.epochs,
        criterion=criterion, 
        optimizer=optimizer,
        metric = metric,
        callbacks=callbacks,
        device="cuda" if torch.cuda.is_available() else "cpu",
        verbose=True
    )

    # Log training history
    for epoch in range(len(history["train_loss"])):
        log_dict = {
            "epoch": epoch,
            "train_loss": history["train_loss"][epoch],
            "valid_loss": history["valid_loss"][epoch],
            "train_score": history["train_score"][epoch],  # garde pour compatibilité
            "valid_score": history["valid_score"][epoch],  # garde pour compatibilité
        }

        # Ajouter toutes les métriques calculées par compute_classification_metrics
        for k, v in history["train_metrics"][epoch].items():
            log_dict[f"train/{k}"] = v
        for k, v in history["valid_metrics"][epoch].items():
            log_dict[f"valid/{k}"] = v

        wandb.log(log_dict)

    # Calculate metrics on the test set
    test_metrics = None
    if X_test_t is not None and y_test_t is not None:
        test_metrics = evaluate(
            model, X_test_t, y_test_t, 
            device = "cuda" if torch.cuda.is_available() else "cpu",
            verbose = True
        )

    # Log final metrics
    summary_log = {
        "train_loss_summary": history["train_loss"][-1],
        "valid_loss_summary": history["valid_loss"][-1],
        "train_score_summary": history["train_score"][-1],
        "valid_score_summary": history["valid_score"][-1],
    }

    for k, v in history["valid_metrics"][-1].items():
        summary_log[f"valid_{k}_summary"] = v

    if test_metrics is not None:
        for k, v in test_metrics.items():
            summary_log[f"test/test_{k}"] = v

    wandb.log(summary_log)
