from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import torch

def compute_classification_metrics(preds, targets, num_classes=2):
    """
    preds: torch.Tensor (N, C)
    targets: torch.Tensor (N,)
    """
    preds_np = preds.softmax(dim=1).cpu().numpy()
    targets_np = targets.cpu().numpy()

    y_pred = preds_np.argmax(axis=1)

    metrics = {
        "accuracy": accuracy_score(targets_np, y_pred),
        "precision": precision_score(targets_np, y_pred, average="macro", zero_division=0),
        "recall": recall_score(targets_np, y_pred, average="macro", zero_division=0),
        "f1": f1_score(targets_np, y_pred, average="macro", zero_division=0),
    }

    if num_classes == 2:
        metrics["auc"] = roc_auc_score(targets_np, preds_np[:, 1])

    return metrics
