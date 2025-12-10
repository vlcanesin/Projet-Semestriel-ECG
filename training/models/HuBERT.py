from transformers import AutoModel
import torch
import torch.nn as nn
import torch.optim as optim
from training.trainfuncs import train_validation  # utilise la fonction de training existante

class HuBERT_ECG_FineTune(nn.Module):
    def __init__(self, num_classes=2, model_name="Edoardo-BS/hubert-ecg-base", freeze_encoder=True):
        super().__init__()
        # Encoder HuBERT
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=True)

        # Option de freeze
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        hidden_size = self.encoder.config.hidden_size

        # Classifier similaire à VGG_RNN decision head
        self.decision_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x: [batch, 1, seq_len] → [batch, seq_len]
        if x.ndim == 3:
            x = x.squeeze(1)
        # Encoder
        outputs = self.encoder(input_values=x)
        # Embedding pour la classification
        # Ici on pool avec la moyenne sur la dimension temporelle
        emb = outputs.last_hidden_state.mean(dim=1)  # [batch, hidden]
        # Classifier
        logits = self.decision_head(emb)            # [batch, num_classes]
        return logits


def make_hubert_ecg(**model_params):
    freeze = model_params.get("freeze_encoder", True)
    model_name = model_params.get("model_name", "Edoardo-BS/hubert-ecg-base")
    return HuBERT_ECG_FineTune(num_classes=2, model_name=model_name, freeze_encoder=freeze)


def train_hubert_return_history(X_train_t, y_train_t, X_val_t, y_val_t,
                                model_params=None,
                                epochs=5,
                                lr=1e-4,
                                device=None,
                                verbose=True):
    """
    Train the HuBERT_ECG_FineTune on given tensors and return the history dict
    (compatible with the history shape used elsewhere).
    X_...: torch.Tensor (B, 1, seq) or (B, seq)
    y_...: torch.Tensor (B,)
    model_params: dict forwarded to HuBERT_ECG_FineTune constructor keys: num_classes, model_name, freeze_encoder
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_params = model_params or {}
    num_classes = model_params.get("num_classes", 2)
    model_name = model_params.get("model_name", "Edoardo-BS/hubert-ecg-base")
    freeze = model_params.get("freeze_encoder", True)

    model = HuBERT_ECG_FineTune(num_classes=num_classes, model_name=model_name, freeze_encoder=freeze)
    model.to(device)

    # only optimize params that require grad (encoder might be frozen)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = nn.CrossEntropyLoss()

    # Ensure inputs on correct device
    X_train_t = X_train_t.to(device)
    y_train_t = y_train_t.to(device)
    X_val_t = X_val_t.to(device)
    y_val_t = y_val_t.to(device)

    history = train_validation(
        model,
        X_train_t, y_train_t,
        X_val_t, y_val_t,
        epochs=epochs,
        criterion=criterion,
        optimizer=optimizer,
        metric=lambda outputs, targets: (outputs.argmax(dim=1) == targets).float().mean().item(),
        callbacks=None,
        verbose=verbose
    )

    return history

if __name__ == "__main__":
    # petit test local: entraîne 1 epoch sur des données aléatoires et affiche la history
    x_tr = torch.randn(8, 1, 5000)
    y_tr = torch.randint(0, 2, (8,))
    x_val = torch.randn(4, 1, 5000)
    y_val = torch.randint(0, 2, (4,))
    h = train_hubert_return_history(x_tr, y_tr, x_val, y_val, epochs=1, lr=1e-4)
    print("History keys:", h.keys())
    print("Example train loss:", h["train_loss"][:5])
