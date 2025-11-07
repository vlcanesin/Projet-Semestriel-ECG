import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super().__init__() #note: super refers to nn.Module

        #note: nn.Sequential creates a block
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=5, padding=2),
            nn.BatchNorm1d(num_features=16),
            nn.ReLU(), #note: ReLU makes the neural network non-linear
            nn.MaxPool1d(kernel_size=2)
        )

        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )

        self.block3 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2),
            nn.BatchNorm1d(num_features=64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.dropout = nn.Dropout(0.5)

        self.lstm = nn.LSTM(input_size=64, hidden_size=32, batch_first=True) #note: LSTM is a type of RNN layer that is good for sequence data
        self.fc = nn.Linear(32, 2)
        self.act_out = nn.Sigmoid()

        #self.fc = nn.Linear(64*312, 2) #note: 625 = 5000/2/2/2 and fc corresponds to fully connected/dense layer

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = x[:, -1, :]        
        x = self.dropout(x)
        x = self.fc(x)
        x = self.act_out(x)
        return x
    
    