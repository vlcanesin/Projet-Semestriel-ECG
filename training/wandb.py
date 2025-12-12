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
    
    y_true_val = history["valid_targets"][-1].numpy()
    y_pred_val = history["valid_preds"][-1].argmax(axis=1)

    y_true_train = history["train_targets"][-1].numpy()
    y_pred_train = history["train_preds"][-1].argmax(axis=1)

    
    print("=========== Metric validation ==================")
    eval_v = MetricsEvaluator(y_true_val, y_pred_val)
    eval_v.summary()
    eval_v.confusion_matrix()

    print("=========== Metric training ==================")
    eval_t = MetricsEvaluator(y_true_val, y_pred_val)
    eval_t.summary()
    eval_t.confusion_matrix()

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