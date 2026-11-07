# CIFAR-10 PC network (same layers as the MNIST CNN, 3×32×32 input) and its exact conv-bias update.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from pc_cnn import CNNPCNetwork, PCConvLayer, PCLinearLayer


# conv1 c1×16×16 → conv2 c2×8×8 → 10 outputs; B31 uses (c1, c2) = (32, 64)
class CifarPCNetwork(CNNPCNetwork):
    def __init__(self, c1=8, c2=16, in_channels=3, side=32):
        nn.Module.__init__(self)
        self.widths = (c1, c2)
        self.conv1 = PCConvLayer(in_channels=in_channels, out_channels=c1, kernel_size=3, stride=2, padding=1, activation=nn.ReLU())
        self.conv2 = PCConvLayer(in_channels=c1, out_channels=c2, kernel_size=3, stride=2, padding=1, activation=nn.ReLU())
        self.output_layer = PCLinearLayer(input_size=c2 * (side // 4) * (side // 4), output_size=10)


class CifarPCNetworkExactBias(CifarPCNetwork):
    def learn(self, learning_rate=0.01):
        with torch.no_grad():
            for layer in (self.conv1, self.conv2):
                raw_prediction = layer.conv(layer.lower_state)
                local_signal = layer.prediction_error() * (raw_prediction > 0).float()
                batch_size = layer.lower_state.size(0)
                weight_update = torch.nn.grad.conv2d_weight(layer.lower_state, layer.conv.weight.shape, local_signal,
                                                            stride=layer.conv.stride, padding=layer.conv.padding) / batch_size
                # Exact conv-bias step: sum over positions (the MNIST class uses the mean, 1/(H·W) of the gradient)
                bias_update = local_signal.sum(dim=(2, 3)).mean(dim=0)
                layer.conv.weight += (learning_rate * weight_update)
                layer.conv.bias += (learning_rate * bias_update)
        self.output_layer.update_weights(learning_rate)


def load_model(path, width):
    m = CifarPCNetwork(*width)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m
