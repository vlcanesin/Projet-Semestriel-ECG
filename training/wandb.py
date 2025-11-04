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

    # Log final metrics
    wandb.log({
        "histories": histories,
        "train_loss": summary["train_loss"],
        "valid_loss": summary["valid_loss"],
        "train_score": summary["train_score"],
        "valid_score": summary["valid_score"],
    })
