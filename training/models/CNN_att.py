import torch.nn as nn
import torch.nn.functional as F

# Modèle pris des travaux de Zakaria: CNN_att_gru_task5
class ECG_att(nn.Module):
    def __init__(self, dropout_p = 0.0, n_heads=32):
        super(ECG_att, self).__init__()

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(num_features=16)
        # self.gn1 = nn.GroupNorm(num_groups=8, num_channels=16)
        self.pool1 = nn.MaxPool1d(kernel_size=2)

        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(num_features=32)
        # self.gn2 = nn.GroupNorm(num_groups=8, num_channels=32)
        self.pool2 = nn.MaxPool1d(kernel_size=2)

        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm1d(num_features=64)
        # self.gn3 = nn.GroupNorm(num_groups=8, num_channels=64)
        self.pool3 = nn.MaxPool1d(kernel_size=2)


        self.conv4 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(num_features=128)
        # self.gn4 = nn.GroupNorm(num_groups=8, num_channels=128)
        self.pool4 = nn.MaxPool1d(kernel_size=2)

        self.dropout = nn.Dropout(p=dropout_p)

        self.attn = nn.MultiheadAttention(embed_dim=128, num_heads=n_heads, batch_first=True)


        self.fc1 = nn.Linear(128, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x=self.bn1(x)
        x=self.pool1(x)

        x = F.relu(self.conv2(x))
        x=self.bn2(x)
        x=self.pool2(x)

        x = F.relu(self.conv3(x))
        x=self.bn3(x)
        x=self.pool3(x)

        x = F.relu(self.conv4(x))
        x=self.bn4(x)
        x=self.pool4(x)

        x = self.dropout(x)
        x = x.permute(0, 2, 1)

        x, _ = self.attn(x, x, x)
        x = x.mean(dim=1)


        x = F.relu(self.fc1(x))

        return x