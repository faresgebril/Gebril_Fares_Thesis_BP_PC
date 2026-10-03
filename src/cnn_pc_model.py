import torch
import torch.nn as nn
import torch.nn.functional as F

class PCConvLayer(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            activation=None
    ):
        super().__init__()
        self.conv=nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        self.activation=(
            activation if activation is not None
            else nn.Identity())
        self.lower_state=None
        self.state=None

    def predict(self,lower_state):
        prediction=self.conv(lower_state)
        return self.activation(prediction)
    
    def prediction_error(self):
        return self.state-self.predict(self.lower_state)

    def send_error_down(self,error):
        correction=F.conv_transpose2d(
            error,
            self.conv.weight,
            stride=self.conv.stride,
            padding=self.conv.padding,
            output_padding=1
        )
        return correction
    def update_state(self,higher_layer,step_size=0.1):
        with torch.no_grad():
            local_error=self.prediction_error()
            higher_error=higher_layer.prediction_error()
            correction=higher_layer.send_error_down(higher_error)
            self.state=self.state+step_size*(correction-local_error)
            self.state=self.state.clamp(min=0.0)
            higher_layer.lower_state=self.state

    def update_weights(self,learning_rate=0.01):
        with torch.no_grad():
            raw_prediction=self.conv(self.lower_state)
            error=self.prediction_error()
            if isinstance(self.activation,nn.ReLU):
                activation_derivative=(raw_prediction>0).float()
                local_signal=(error*activation_derivative)
            else:
                local_signal=error
            batch_size=self.lower_state.size(0)
            weight_update=torch.nn.grad.conv2d_weight(
                self.lower_state,
                self.conv.weight.shape,
                local_signal,
                stride=self.conv.stride,
                padding=self.conv.padding
            )/batch_size
            bias_update=local_signal.mean(dim=(0,2,3))
            self.conv.weight+=(learning_rate*weight_update)
            self.conv.bias+=(learning_rate*bias_update)

class PCLinearLayer(nn.Module):
    def __init__(
            self,
            input_size,
            output_size,
            activation=None
    ):
        super().__init__()
        self.linear=nn.Linear(input_size,output_size)
        self.activation= (
            activation if activation is not None
            else nn.Identity()
        )
        self.lower_state=None
        self.state=None
    def predict (self,lower_state):
        prediction=self.linear(lower_state)
        return self.activation(prediction)

    def prediction_error(self):
        return self.state-self.predict(self.lower_state)

    def send_error_down(self,error):
        correction=(error@self.linear.weight)
        return correction

    def update_weights(self,learning_rate=0.01):
        with torch.no_grad():
            prediction=self.linear(self.lower_state)  
            error=self.prediction_error()
            if isinstance(self.activation,nn.ReLU):
                activation_derivative = (prediction > 0).float()
                local_signal = (error * activation_derivative)
            else:
                local_signal=error
            batch_size=self.lower_state.size(0)
            weight_update = (local_signal.T @ self.lower_state) / batch_size
            bias_update = local_signal.mean(dim=0)
            self.linear.weight += (learning_rate * weight_update)
            self.linear.bias += (learning_rate * bias_update)

class CNNPCNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=PCConvLayer(
            in_channels=1,
            out_channels=8,
            kernel_size=3,
            stride=2,
            padding=1,
            activation=nn.ReLU()
        )
        self.conv2=PCConvLayer(
            in_channels=8,
            out_channels=16,
            kernel_size=3,
            stride=2,
            padding=1,
            activation=nn.ReLU()
        )

        self.output_layer=PCLinearLayer(
            input_size=16*7*7,
            output_size=10
        )

    def forward(self,x):
        x=self.conv1.predict(x)
        x=self.conv2.predict(x)
        x=torch.flatten(x,start_dim=1)
        scores=self.output_layer.predict(x)
        return scores

    def initialize_states(self,x,target=None):
        self.conv1.lower_state=x
        self.conv1.state=(self.conv1.predict(x).detach())
        self.conv2.lower_state=self.conv1.state
        self.conv2.state=(self.conv2.predict(self.conv1.state).detach())
        flattened=torch.flatten(self.conv2.state,start_dim=1)
        self.output_layer.lower_state=flattened
        if target is not None:
            self.output_layer.state=(F.one_hot(target,num_classes=10).float())
        else:
            self.output_layer.state=(self.output_layer.predict(flattened).detach())

    def infer(self,steps=10,step_size=0.1):
        for _ in range (steps):
            conv2_error=self.conv2.prediction_error()
            output_error=self.output_layer.prediction_error()
            correction_flat=(self.output_layer.send_error_down(output_error))
            correction=correction_flat.reshape(self.conv2.state.shape)
            self.conv2.state = (self.conv2.state+ step_size * (correction - conv2_error))
            self.conv2.state = (self.conv2.state.clamp(min=0.0))
            self.output_layer.lower_state = (
            torch.flatten(self.conv2.state,start_dim=1))
            self.conv1.update_state(self.conv2,step_size)
    
    def energy(self):
        conv1_error = (self.conv1.prediction_error())
        conv2_error = (self.conv2.prediction_error())
        output_error = (self.output_layer.prediction_error())
        conv1_energy = (conv1_error.square().flatten(start_dim=1).sum(dim=1))
        conv2_energy = (conv2_error.square().flatten(start_dim=1).sum(dim=1))
        output_energy = (output_error.square().sum(dim=1))
        total_energy = (conv1_energy+ conv2_energy+ output_energy)
        return 0.5 * total_energy.mean()
   
    def learn(self, learning_rate=0.01):
        self.conv1.update_weights(learning_rate)
        self.conv2.update_weights(learning_rate)
        self.output_layer.update_weights(learning_rate)


if __name__ == "__main__":
    images = torch.randn(4, 1, 28, 28)
    labels = torch.tensor([0, 1, 2, 3])
    model = CNNPCNetwork()
    scores = model(images)
    print("CNN PC output shape:", scores.shape)
    model.initialize_states(images, labels)
    print("Conv1 state:", model.conv1.state.shape)
    print("Conv2 state:", model.conv2.state.shape)
    print("Output state:", model.output_layer.state.shape)
    print("Output states:")
    print(model.output_layer.state)
    initial_energy = model.energy().item()
    old_conv1_state = model.conv1.state.clone()
    old_conv2_state = model.conv2.state.clone()
    model.infer()
    final_energy = model.energy().item()
    print("Initial energy:", initial_energy)
    print("Final energy:", final_energy)
    print("Energy decreased:", final_energy < initial_energy)
    print(
        "Conv1 changed after inference:",
        not torch.equal(old_conv1_state, model.conv1.state)
    )
    print(
        "Conv2 changed after inference:",
        not torch.equal(old_conv2_state, model.conv2.state)
    )
    old_conv1_weights = model.conv1.conv.weight.clone()
    old_conv2_weights = model.conv2.conv.weight.clone()
    old_output_weights = model.output_layer.linear.weight.clone()
    model.learn()
    print(
        "Conv1 weights changed:",
        not torch.equal(
            old_conv1_weights,
            model.conv1.conv.weight
        )
    )
    print(
        "Conv2 weights changed:",
        not torch.equal(
            old_conv2_weights,
            model.conv2.conv.weight
        )
    )
    print(
        "Output weights changed:",
        not torch.equal(
            old_output_weights,
            model.output_layer.linear.weight
        )
    )