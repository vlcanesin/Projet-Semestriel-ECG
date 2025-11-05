import ECG_CNN as ecg_cnn
from CNN_Att_gru_task5 import ECG_att as cnn_att_gru_task5
from CNN_ResNet_task5 import ECG_CNN as cnn_resnet_task5
from Resnet1D import CNN1D as Resnet1D


def get_model(model_name):
    if model_name == "CNN_att_gru_task5":
        return cnn_att_gru_task5()
    elif model_name == "CNN_ResNet_task5":
        return cnn_resnet_task5()
    elif model_name == "ECG_CNN":
        return ecg_cnn()
    elif model_name == "Resnet1D":
        return CNN1D()
    else:
        raise ValueError(f"Model {model_name} not recognized.")
