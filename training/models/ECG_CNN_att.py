import torch.nn as nn
import torch

class ECG_CNN_att(nn.Module):
    def __init__(self, input_shape=(1, 5000,), dropout_p=0.3, n_heads=32):
        super(ECG_CNN_att, self).__init__()



        self.conv2 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5,padding=2)

        self.pool2 = nn.MaxPool1d(kernel_size=2)
        self.bn2 = nn.BatchNorm1d(num_features=32)

        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3,padding=1)

        self.pool3 = nn.MaxPool1d(kernel_size=2)
        self.bn3 = nn.BatchNorm1d(num_features=64)
        # self.gn3 = nn.GroupNorm(num_groups=8, num_channels=64)

        self.conv4 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3,padding=1)

        self.pool4 = nn.MaxPool1d(kernel_size=2)
        self.bn4 = nn.BatchNorm1d(num_features=128)
        # self.gn4 = nn.GroupNorm(num_groups=8, num_channels=128)

        self.conv5 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3,padding=1)

        self.pool5 = nn.MaxPool1d(kernel_size=2)
        self.bn5 = nn.BatchNorm1d(num_features=256)
        # self.gn5 = nn.GroupNorm(num_groups=8, num_channels=256)

        self.leaky_relu = nn.LeakyReLU(0.001)
        self.dropout = nn.Dropout(p=dropout_p)
        
        self.attn = nn.MultiheadAttention(embed_dim=256, num_heads=n_heads, batch_first=True)


        with torch.no_grad():
            x = torch.randn(1, *input_shape)
            x = self.get_conv_output(x)
            x = x.transpose(1, 2)        
            x, _ = self.attn(x, x, x)     
            flattened_size = x.reshape(1, -1).size(1)

        self.fc1 = nn.Linear(flattened_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 2)
        self.act_out = nn.Sigmoid()
        

        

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


        x = x.transpose(1, 2)          
        x, _ = self.attn(x, x, x)

        x = x.reshape(x.size(0), -1)

        x = self.leaky_relu(self.fc1(x))
        x = self.dropout(x)

        x = self.leaky_relu(self.fc2(x))
        x = self.dropout(x)

        x = self.fc3(x)
        x = self.act_out(x)
        return x

    def get_conv_output(self, x):
        x = self.conv2(x)
        x = self.pool2(x)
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
        return x