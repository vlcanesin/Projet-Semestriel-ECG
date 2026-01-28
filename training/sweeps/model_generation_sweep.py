import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import wandb
from training.wandb import train_with_cv, train
from training.models.modelGeneration import VGG_RNN
from training.utils import get_data_task3

from training.trainfuncs import EarlyStoppingCallback, ReduceLROnPlateauCallback
from training.dataset import AugmentedDataset
from training.augmentation import AddNoise, TimeShift, MagWarping
from utils.seed import set_seed

def make_vgg_rnn(**model_params):
    attention_dim = model_params["initial_kernel_amount"] if model_params["use_attention"] else None
    attention_heads = model_params["attention_heads"]
    attn_head = None
    if attention_dim is not None:
        attn_head = nn.MultiheadAttention(embed_dim=attention_dim, num_heads=attention_heads, batch_first=True)

    model_params.pop("attention_dim", None)
    model_params.pop("attention_heads", None)
    model_params.pop("use_attention", None)

    return VGG_RNN(
        input_channels=1,
        num_classes=2,
        seq_len=5000,
        attention_head=attn_head,
        **model_params
    )

def main_cv(cross_validate=True, data_augmented=True): 
    if cross_validate:
        X, y, groups = get_data_task3(type="patient")
        X = torch.cat(X[:1], dim=0)             # concatenate train and validation
        y = torch.cat(y[:1], dim=0)             # concatenate train and validation
        groups = torch.cat(groups[:1], dim=0)   # concatenate train and validation

        if data_augmented:
            wandb.agent(
                sweep_id, 
                function=lambda: train_with_cv(
                    project_name, X, y, make_vgg_rnn, 
                    loss_fn, optimizer_class, metric_fn,
                    AugmentedDataset, 
                    {
                        "p": 1.0,
                        "augmentations": [
                            AddNoise(noise_level=0.03, prob=0.175),   # 0.1 -> 0.03
                            TimeShift(max_shift=500, prob=0.06),
                            MagWarping(n_knots=12, sigma=0.2, prob=0.13)
                        ]
                    },
                    [EarlyStoppingCallback(patience=10, min_delta=0)],
                    groups=groups
                ), 
                count=30
            )
        else:
            wandb.agent(
                sweep_id, 
                function=lambda: train_with_cv(
                    project_name, X, y, make_vgg_rnn, 
                    loss_fn, optimizer_class, metric_fn,
                    callbacks=[EarlyStoppingCallback(patience=10, min_delta=0)],
                    groups=groups
                ), 
                count=30
            )

    else:
        X, y, _ = get_data_task3(type="patient")
        X_train, X_valid, X_test = X
        y_train, y_valid, y_test = y

        if data_augmented:
            wandb.agent(
                sweep_id, 
                function=lambda: train(
                    project_name, X_train, y_train, X_valid, y_valid, make_vgg_rnn, 
                    loss_fn, optimizer_class, metric_fn,
                    AugmentedDataset, 
                    {
                        "p": 1.0,
                        "augmentations": [
                            AddNoise(noise_level=0.03, prob=0.175),   # 0.1 -> 0.03
                            TimeShift(max_shift=500, prob=0.06),
                        MagWarping(n_knots=12, sigma=0.2, prob=0.13)
                        ]
                    },  
                    callbacks=[
                        EarlyStoppingCallback(patience=20, min_delta=0.0),
                        # ReduceLROnPlateauCallback(patience=10, factor=0.3)
                    ],
                    X_test_t=X_test, y_test_t=y_test
                ), 
                count=30
            )
        else:
            wandb.agent(
                sweep_id, 
                function=lambda: train(
                    project_name, X_train, y_train, X_valid, y_valid, make_vgg_rnn, 
                    loss_fn, optimizer_class, metric_fn,
                    callbacks=[
                        EarlyStoppingCallback(patience=20, min_delta=0.0),
                        # ReduceLROnPlateauCallback(patience=10, factor=0.3)
                    ],
                    X_test_t=X_test, y_test_t=y_test
                ), 
                count=30
            )
                
if __name__ == "__main__":
    set_seed(42)

    # Training setup
    loss_fn = nn.CrossEntropyLoss()
    optimizer_class = optim.Adam
    metric_fn = lambda preds, y_true: (preds.argmax(dim=1) == y_true).float().mean()

    project_name = "model-generation-eval-cv-no-aug"
    yaml_path = "./training/sweeps/yaml/vgg_rnn_best.yaml"
    with open(yaml_path, 'r') as f:
        sweep_config = yaml.load(f, Loader=yaml.SafeLoader)

    sweep_id = wandb.sweep(sweep=sweep_config, project=project_name)

    main_cv(cross_validate=True, data_augmented=False)