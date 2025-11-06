import torch.nn as nn

class ECG_CNN(nn.Module):
    def __init__(self):
        super(ECG_CNN, self).__init__()



        self.conv2 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5,padding=2)

        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.bn2 = nn.BatchNorm1d(num_features=32)

        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3,padding=1)

        self.pool3 = nn.MaxPool1d(kernel_size=2)
        self.bn3 = nn.BatchNorm1d(num_features=64)

        self.conv4 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3,padding=1)

        self.pool4 = nn.MaxPool1d(kernel_size=2)
        self.bn4 = nn.BatchNorm1d(num_features=128)

        self.conv5 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3,padding=1)

        self.pool5 = nn.MaxPool1d(kernel_size=2)
        self.bn5 = nn.BatchNorm1d(num_features=256)



        self.fc1 = nn.Linear(256*25, 128)
        self.dropout = nn.Dropout(p=0.3)

        self.fc2 = nn.Linear(128, 64)
        self.dropout = nn.Dropout(p=0.3)
        self.fc3 = nn.Linear(64, 2)

        self.leaky_relu = nn.LeakyReLU(0.001)

    def forward(self, x):



        x = self.conv2(x)

        x = self.pool2(x)    # [batch, 32, longueur]
        x = self.bn2(x)
        x = self.leaky_relu(x)

        x = self.conv3(x)

        x = self.pool3(x)
        x = self.bn3(x)
        x = self.leaky_relu(x)

        x = self.conv4(x)

        x = self.pool4(x)
        x = self.bn4(x)
        x = self.leaky_relu(x)

        x = self.conv5(x)

        x = self.pool5(x)
        x = self.bn5(x)
        x = self.leaky_relu(x)




        x = x.view(x.size(0), -1)

        x = self.leaky_relu(self.fc1(x))
        x = self.dropout(x)

        x = self.leaky_relu(self.fc2(x))
        x = self.dropout(x)

        x = self.fc3(x)
        return x