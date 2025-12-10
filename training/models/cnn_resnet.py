import torch
import torch.nn as nn
import torch.nn.functional as F

class BlockResiduel(nn.Module):
    def __init__(self,channels):
        super(BlockResiduel, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=3,padding=1)
        self.bn1 = nn.BatchNorm1d(num_features=channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=channels, out_channels=channels, kernel_size=3,padding=1)
        self.bn2 = nn.BatchNorm1d(num_features=channels)

    def forward(self, x):

        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)

class CNN_Res(nn.Module):
    def __init__(self, dropout_p=0.3):
        super(CNN_Res, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(num_features=16)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        self.resblock1 = BlockResiduel(channels=16)

        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(num_features=32)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        self.resblock2 = BlockResiduel(channels=32)

        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(num_features=64)
        self.pool3 = nn.MaxPool1d(kernel_size=2)

        self.resblock3 = BlockResiduel(channels=64)


        self.conv4 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(num_features=128)
        self.pool4 = nn.MaxPool1d(kernel_size=2)

        self.resblock4 = BlockResiduel(channels=128)

        # 5000 = X_train.shape[2]
        self.fc1 = nn.Linear(128 * (5000 // 16), 256)
        self.drop1 = nn.Dropout(dropout_p)

        self.fc2 = nn.Linear(256, 64)
        self.drop2 = nn.Dropout(dropout_p)
        self.fc3 = nn.Linear(64, 2)

    def forward(self, x):
        x = self.conv1(x)     # [batch, 32, longueur]
        x = self.bn1(x)
        x = self.pool1(x)       # normalisation sur chaque canal
        x = F.relu(x)
        x = self.resblock1(x)

        x = self.conv2(x)     # [batch, 32, longueur]
        x = self.bn2(x)
        x = self.pool2(x)       # normalisation sur chaque canal
        x = F.relu(x)
        x = self.resblock2(x)

        x = self.conv3(x)     # [batch, 32, longueur]
        x = self.bn3(x)
        x = self.pool3(x)      # normalisation sur chaque canal
        x = F.relu(x)
        x=self.resblock3(x)

        x = self.conv4(x)     # [batch, 32, longueur]
        x = self.bn4(x)
        x = self.pool4(x)       # normalisation sur chaque canal
        x = F.relu(x)
        x=self.resblock4(x)

        x = x.flatten(1)

        x = self.drop1(F.relu(self.fc1(x)))
        x = self.drop2(F.relu(self.fc2(x)))

        x = self.fc3(x)
        return x

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal.mean()