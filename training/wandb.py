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
    metric_names = histories[0]["valid_metrics"][0].keys()
    avg_metrics = {}
    for m in metric_names:
        avg_metrics[f"train/{m}"] = np.mean(
            [ [e[m] for e in h["train_metrics"]] for h in histories ], axis=0
        )
        avg_metrics[f"valid/{m}"] = np.mean(
            [ [e[m] for e in h["valid_metrics"]] for h in histories ], axis=0
        )

    # Puis log epoch par epoch
    for epoch in range(len(avg_metrics["train/accuracy"])):  # n'importe quelle métrique pour la longueur
        log_dict = {
            "epoch": epoch,
            "train_loss": np.mean([h["train_loss"][epoch] for h in histories]),
            "valid_loss": np.mean([h["valid_loss"][epoch] for h in histories]),
            "train_score": np.mean([h["train_score"][epoch] for h in histories]),
            "valid_score": np.mean([h["valid_score"][epoch] for h in histories]),
        }
        for m in metric_names:
            log_dict[f"train/{m}"] = avg_metrics[f"train/{m}"][epoch]
            log_dict[f"valid/{m}"] = avg_metrics[f"valid/{m}"][epoch]
        wandb.log(log_dict)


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


    # Log final metrics
    summary_log = {
    "train_loss_summary": history["train_loss"][-1],
    "valid_loss_summary": history["valid_loss"][-1],
    "train_score_summary": history["train_score"][-1],
    "valid_score_summary": history["valid_score"][-1],
    }

    for k, v in history["valid_metrics"][-1].items():
        summary_log[f"valid_{k}_summary"] = v

    wandb.log(summary_log)
