import wandb
import torch
import numpy as np
from training.trainfuncs import cross_validate
from training.trainfuncs import train_validation

def train_with_cv(project_name, X, y, model_class, criterion, optimizer_class, metric):
    # Initialize W&B run
    wandb.init(project=project_name)

    config = wandb.config  # access hyperparameters
    optimizer_params = {"lr": config.lr}

    # Run cross-validation
    histories, summary = cross_validate(
        X, y, model_class,
        model_params=config.model_params,
        k=config.k_folds,
        groups=None if config.groups == "none" else config.groups,
        stratified=config.stratified,
        batch_size=config.batch_size,
        epochs=config.epochs,
        criterion=criterion,
        optimizer_class=optimizer_class,
        optimizer_params=optimizer_params,
        metric=metric,
        device="cuda" if torch.cuda.is_available() else "cpu",
        verbose=False,
    )

    # Right-pad all histories with the last value
    padded = {
        "train_loss": [],
        "valid_loss": [],
        "train_score": [],
        "valid_score": [],
    }

    max_len = max(len(h["train_loss"]) for h in histories)

    for h in histories:
        for key in padded.keys():
            padded[key].append(h[key] + [h[key][-1]] * (max_len - len(h[key])))

    # Convert to numpy & compute averages over folds
    avg_metrics = {
        key: np.mean(np.array(values), axis=0).tolist()
        for key, values in padded.items()
    }
    for epoch in range(len(avg_metrics["train_loss"])):
        wandb.log({
            "train_loss": avg_metrics["train_loss"][epoch],
            "valid_loss": avg_metrics["valid_loss"][epoch],
            "train_score": avg_metrics["train_score"][epoch],
            "valid_score": avg_metrics["valid_score"][epoch]
        })

    # Log final metrics
    wandb.log({
        "train_loss_summary": summary["train_loss"],
        "valid_loss_summary": summary["valid_loss"],
        "train_score_summary": summary["train_score"],
        "valid_score_summary": summary["valid_score"],
    })

def train(project_name, X_train_t, y_train_t, X_val_t, y_val_t, model_class, criterion, optimizer_class, metric):
    # Initialize W&B run
    wandb.init(project=project_name)

    config = wandb.config  # access hyperparameters
    optimizer_params = {"lr": config.lr}

    model = model_class()
    optimizer = optimizer_class(model.parameters(), **(optimizer_params or {}))

    # Run cross-validation
    histories = train_validation(model, 
        X_train_t, y_train_t, X_val_t, y_val_t,
        epochs=100,
        criterion=criterion, 
        optimizer=optimizer,
        metric = metric,
        verbose=True)

    # Log training history
    for fold_idx, history in enumerate(histories):
        for epoch in range(len(history["train_loss"])):
            metrics = {
                "fold": fold_idx,
                "epoch": epoch,
                "train_loss": history["train_loss"][epoch],
                "valid_loss": history["valid_loss"][epoch],
                "train_score": history["train_score"][epoch],
                "valid_score": history["valid_score"][epoch],
            }
            wandb.log(metrics)

    # Log final metrics
    wandb.log({
        "train_loss_summary": histories["train_loss"],
        "valid_loss_summary": histories["valid_loss"],
        "train_score_summary": histories["train_score"],
        "valid_score_summary": histories["valid_score"],
    })