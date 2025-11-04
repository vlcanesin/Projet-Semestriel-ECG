import torch
import torch.nn as nn
import torch.optim as optim
import sys, os
import wandb
from training.wandb import train_with_cv
from training.tests.utils import make_regression_model

if __name__ == "__main__":
    torch.manual_seed(42)

    # Add project root to the path (resolve import issues)
    project_root = os.path.abspath(os.path.join(os.getcwd(), '../..'))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    # synthetic data (N samples)
    N = 128
    X = torch.randn(N, 5).to(torch.float32)
    # generate targets with a linear function + noise
    true_w = torch.tensor([0.5, -1.2, 0.0, 0.3, 0.1]).unsqueeze(1)
    y = (X @ true_w + 0.2 * torch.randn(N, 1)).to(torch.float32)

    # Training setup
    loss_fn = nn.MSELoss()
    optimizer_class = optim.SGD

    # This could also be saved in a JSON/YAML file
    sweep_config = {
        "method": "bayes",  # or "random", "grid"
        "metric": {"name": "valid_loss", "goal": "minimize"},
        "parameters": {
            "lr": {"distribution": "log_uniform_values", "min": 1e-4, "max": 1e-1},
            "model_params": {"values": [
                {"hidden_dims": (16,)},
                {"hidden_dims": (32, 16)},
                {"hidden_dims": (64, 32, 16)},
            ]},
            "k_folds": {"value": 5},
            "groups": {"value": None},
            "stratified": {"value": False},
            "batch_size": {"values": [16, 32, 64]},
            "epochs": {"value": 50}
        }
    }

    project_name = "test-cv-sweep"

    # Create a sweep
    sweep_id = wandb.sweep(sweep_config, project=project_name)

    # Launch agent
    wandb.agent(sweep_id, function=lambda: train_with_cv(project_name, X, y, make_regression_model, loss_fn, optimizer_class, loss_fn), count=20)