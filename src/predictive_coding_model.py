import torch
import torch.nn as nn

class PCLayer(nn.Module):
    def __init__(self,input_size,output_size,activation=None):
        super().__init__()
        self.linear=nn.Linear(input_size,output_size)
        self.activation=(activation if activation is not None else nn.Identity())
        self.lower_state=None
        self.state=None
    def predict(self,lower_state):
        return self.activation(self.linear(lower_state))
    def prediction_error(self):
        return self.state-self.predict(self.lower_state)
    def update_state(self,higher_layer, step_size=0.1):
        with torch.no_grad():
            local_error=self.prediction_error()
            higher_error=higher_layer.prediction_error()
            correction=higher_error @ higher_layer.linear.weight
            self.state=self.state+step_size*(correction-local_error)
            self.state=self.state.clamp(min=0.0)
            higher_layer.lower_state=self.state
    def update_weights(self,learning_rate=0.01):
        with torch.no_grad():
            prediction=self.linear(self.lower_state)
            error=self.prediction_error()
            if isinstance(self.activation,nn.ReLU):
                activation_derivative=(prediction>0).float()
                local_signal=error*activation_derivative
            else:
                local_signal=error
            batch_size=self.lower_state.size(0)
            weight_update=(local_signal.T @ self.lower_state)/batch_size
            bias_update=local_signal.mean(dim=0)
            self.linear.weight += learning_rate * weight_update
            self.linear.bias += learning_rate * bias_update

    

class PCNetwork(nn.Module):

    def __init__(self):
        super().__init__()
        self.hidden_layer = PCLayer(28 * 28,64,nn.ReLU())
        self.output_layer = PCLayer(64,10)
        self.layers = [self.hidden_layer,self.output_layer]

    def forward(self,x):
        x=torch.flatten(x,start_dim=1)
        hidden=self.hidden_layer.predict(x)
        scores=self.output_layer.predict(hidden)
        return scores
    def initialize_states(self,x,target=None):
        x=torch.flatten(x,start_dim=1)
        self.hidden_layer.lower_state=x
        self.hidden_layer.state=self.hidden_layer.predict(x).detach()
        self.output_layer.lower_state=self.hidden_layer.state
        if target is not None:
            self.output_layer.state=torch.nn.functional.one_hot(target,num_classes=10).float()
        else:
            self.output_layer.state=self.output_layer.predict(self.hidden_layer.state).detach()

    def infer(self,steps=10,step_size=0.1):
        for _ in range (steps):
            self.hidden_layer.update_state(self.output_layer,step_size)

    def energy(self):
        hidden_error=self.hidden_layer.prediction_error()
        output_error=self.output_layer.prediction_error()
        hidden_energy = hidden_error.square().sum(dim=1)
        output_energy = output_error.square().sum(dim=1)
        return 0.5 * (hidden_energy + output_energy).mean()
    
    def learn(self,learning_rate=0.01):
            for layer in self.layers:
                layer.update_weights(learning_rate)
              

if __name__ == "__main__":

    pc_model = PCNetwork()

    images = torch.randn(4, 1, 28, 28)

    labels = torch.tensor([
        0, 1, 2, 3
    ])

    pc_model.initialize_states(
        images,
        labels
    )

    initial_energy = pc_model.energy().item()

    pc_model.infer()

    final_energy = pc_model.energy().item()

    print("Initial energy:", initial_energy)
    print("Final energy:", final_energy)
    print(
        "Energy decreased:",
        final_energy < initial_energy
    )

    old_weights = (
        pc_model.hidden_layer.linear.weight.clone()
    )

    pc_model.learn()

    new_weights = (
        pc_model.hidden_layer.linear.weight
    )

    print(
        "Weights changed:",
        not torch.equal(old_weights, new_weights)
    )

    scores = pc_model(images)

    print(
        "Scores shape:",
        scores.shape
    )

    predictions = scores.argmax(dim=1)

    print(
        "Predictions:",
        predictions
    )