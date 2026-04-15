import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

WASTE_TYPE_MAP = {
    'cardboard': 'Recyclable',
    'glass':     'Recyclable',
    'metal':     'Recyclable',
    'paper':     'Recyclable',
    'plastic':   'Recyclable',
    'trash':     'Hazardous / General',
}

WASTE_TYPE_COLOR = {
    'Recyclable':          '#2e7d32',
    'Hazardous / General': '#c62828',
}


def build_model(num_classes=len(CLASS_NAMES), pretrained=True):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes)
    )
    return model


def load_model(checkpoint_path, device):
    model = build_model(pretrained=False)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.eval()
    return model.to(device)