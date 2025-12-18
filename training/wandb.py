import wandb
import torch
import numpy as np
from training.trainfuncs import cross_validate
from training.trainfuncs import train_validation
from metric import MetricsEvaluator

def train_with_cv(project_name, X, y, model_class, criterion, optimizer_class, metric, callbacks=None, groups=None):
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
    padded_avg_metrics = {
        key: np.mean(np.array(values), axis=0).tolist()
        for key, values in padded.items()
    }

    avg_metrics = {}
    active_folds = {}

    for key in ["train_loss", "valid_loss", "train_score", "valid_score"]:
        # Convert lists of unequal length to a padded 2D array
        data = [h[key] for h in histories]
        max_len = max(len(x) for x in data)

        arr = np.full((len(data), max_len), np.nan)  # Difference: padded with nan
        for i, x in enumerate(data):
            arr[i, :len(x)] = x

        # Mean across histories, ignoring missing values
        avg_metrics[key] = np.nanmean(arr, axis=0)
        active_folds[key] = []
        for epoch in range(max_len):
            active_folds[key].append(sum(epoch < len(h[key]) for h in histories))

    for epoch in range(max_len):
        log_dict = {}

        if epoch < len(padded_avg_metrics["train_loss"]):
            log_dict.update({
                "padded_train_loss": padded_avg_metrics["train_loss"][epoch],
                "padded_valid_loss": padded_avg_metrics["valid_loss"][epoch],
                "padded_train_score": padded_avg_metrics["train_score"][epoch],
                "padded_valid_score": padded_avg_metrics["valid_score"][epoch],
            })

        if epoch < len(avg_metrics["train_loss"]):
            log_dict.update({
                "train_loss": avg_metrics["train_loss"][epoch],
                "valid_loss": avg_metrics["valid_loss"][epoch],
                "train_score": avg_metrics["train_score"][epoch],
                "valid_score": avg_metrics["valid_score"][epoch],
                "active_folds": active_folds["train_loss"][epoch]
            })

        wandb.log(log_dict, step=epoch)

    # Log final metrics
    # wandb.log({
    #     "train_loss_summary": summary["train_loss"],
    #     "valid_loss_summary": summary["valid_loss"],
    #     "train_score_summary": summary["train_score"],
    #     "valid_score_summary": summary["valid_score"],
    # })

def train(project_name, X_train_t, y_train_t, X_val_t, y_val_t, model_class, criterion, optimizer_class, metric, callbacks=None):
    # Initialize W&B run
    wandb.init(project=project_name)

    config = wandb.config  # access hyperparameters

    model = model_class(**config.model_parameters)
    optimizer = optimizer_class(model.parameters(), **config.optimizer_params)

    # Run cross-validation
    history = train_validation(model, 
        X_train_t, y_train_t, X_val_t, y_val_t,
        epochs=config.epochs,
        criterion=criterion, 
        optimizer=optimizer,
        metric = metric,
        callbacks=callbacks,
        verbose=True)


    # Log training history
    for epoch in range(len(history["train_loss"])):
        metrics = {
            "epoch": epoch,
            "train_loss": history["train_loss"][epoch],
            "valid_loss": history["valid_loss"][epoch],
            "train_score": history["train_score"][epoch],
            "valid_score": history["valid_score"][epoch],
        }
        wandb.log(metrics)

    # Log final metrics
    wandb.log({
        "train_loss_summary": history["train_loss"],
        "valid_loss_summary": history["valid_loss"],
        "train_score_summary": history["train_score"],
        "valid_score_summary": history["valid_score"],
    })