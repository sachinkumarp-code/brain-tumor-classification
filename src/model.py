import torch.nn as nn


class BrainTumorModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(in_channels=3, out_channels=16, kernel_size= 3, padding= 1), nn.ReLU(), nn.MaxPool2d(kernel_size=2, stride=2))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(in_features=16 * 112 * 112, out_features=4))

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x