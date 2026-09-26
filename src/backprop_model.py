import torch.nn as nn
import torch


class BackpropNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.network=nn.Sequential(
            nn.Flatten(),
            nn.Linear(28*28,64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )
    def forward(self,x):
        return self.network(x)

if __name__=="__main__":
        model=BackpropNet()
        images=torch.randn(4,1,28,28)
        scores=model(images)

        print(scores.shape)