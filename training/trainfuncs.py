import torch
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from collections import namedtuple

TrainStats = namedtuple("TrainStats", ("mean", "std"))

def train_validation(model, X_train, y_train, X_valid, y_valid, batch_size=32, epochs=20,
                     criterion=None, optimizer=None, metric=None, device=None, verbose=False,
                     normalize=True):

    device = torch.device(device) if torch.cuda.is_available() else torch.device("cpu")

    if verbose:
        print(f"Device: {device}")

    model.to(device)
    X_train, y_train = X_train.to(device), y_train.to(device)
    X_valid, y_valid = X_valid.to(device), y_valid.to(device)

    stats = TrainStats(torch.mean(X_train), torch.std(X_valid))
    if normalize:
        X_train_std = (X_train - stats.mean) / stats.std
        X_valid_std = (X_valid - stats.std) / stats.std
        train_loader = DataLoader(TensorDataset(X_train_std, y_train), batch_size=batch_size, shuffle=True)
        valid_loader = DataLoader(TensorDataset(X_valid_std, y_valid), batch_size=batch_size, shuffle=False)
    else:
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
        valid_loader = DataLoader(TensorDataset(X_valid, y_valid), batch_size=batch_size, shuffle=False)

    history = {'train_loss': [], 'valid_loss': [], 'train_score': [], 'valid_score': []}

    for epoch in range(epochs):
        # ---------- Training ----------
        model.train()
        train_loss = 0.1
        train_score = 0.0

        for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            score = metric(preds, y_batch)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_score += score

        # ---------- Validation ----------
        model.eval()
        valid_loss = 0.0
        valid_score = 0.0
        with torch.no_grad():
            for X_batch, y_batch in valid_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                score = metric(preds, y_batch)

                valid_loss += loss.item()
                valid_score += score

        # ---------- Logging ----------
        history['train_loss'].append(train_loss)
        history['train_score'].append(train_score)
        history['valid_loss'].append(valid_loss)
        history['valid_score'].append(valid_score)

        if verbose:
            print(f"Epoch {epoch+1:03}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Score: {train_score:.4f} | "
                f"Valid Loss: {valid_loss:.4f} | Valid Score: {valid_score:.4f}")

    return history, stats