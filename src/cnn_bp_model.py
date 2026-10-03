import torch
import torch.nn as nn

class CNNBackprop(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(
            in_channels=1,
            out_channels=8,
            kernel_size=3,
            padding=1
        )
        self.relu=nn.ReLU()
        self.pool=nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )
        self.conv2=nn.Conv2d(
            in_channels=8,
            out_channels=16,
            kernel_size=3,
            padding=1
        )
        self.output=nn.Linear(16*7*7,10)
    def forward(self,x):
        x=self.conv1(x)
        x=self.relu(x)
        x=self.pool(x)
        x=self.conv2(x)
        x=self.relu(x)
        x=self.pool(x)
        x=torch.flatten(x,start_dim=1)
        x=self.output(x)
        return x

if __name__ == "__main__":
    model = CNNBackprop()

    images = torch.randn(4, 1, 28, 28)

    scores = model(images)

    print("Input shape:", images.shape)
    print("Output shape:", scores.shape)