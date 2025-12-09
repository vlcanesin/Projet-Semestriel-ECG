import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self, input_shape=(1, 5000,), dropout_p=0.3):
        super().__init__() #note: super refers to nn.Module

        #note: nn.Sequential creates a block

        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=21, padding=2)
        self.pool1 = nn.MaxPool1d(2, 2)
        self.dropout1 = nn.Dropout(dropout_p)

        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=21, padding=2)
        self.pool2 = nn.MaxPool1d(2, 2)
        self.dropout2 = nn.Dropout(dropout_p)
        
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=21, padding=2)
        self.pool3 = nn.MaxPool1d(2, 2)
        self.dropout3 = nn.Dropout(dropout_p)

        self.fc1 = nn.LazyLinear(128)
        self.norm1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.norm2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, 2)
        self.norm3 = nn.BatchNorm1d(2)

        #self.fc = nn.Linear(64*312, 2) #note: 625 = 5000/2/2/2 and fc corresponds to fully connected/dense layer

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        x = self.dropout1(x)
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        x = self.dropout2(x)
        x = F.relu(self.conv3(x))
        x = self.pool3(x)
        x = self.dropout3(x)

        x = torch.flatten(x, 1)  
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.sigmoid(self.fc3(x)) 
        return x
    
    