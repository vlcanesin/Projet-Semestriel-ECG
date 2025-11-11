import wandb
import torch
from training.trainfuncs import cross_validate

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
        groups=config.groups,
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
        "train_loss_summary": summary["train_loss"],
        "valid_loss_summary": summary["valid_loss"],
        "train_score_summary": summary["train_score"],
        "valid_score_summary": summary["valid_score"],
    })
