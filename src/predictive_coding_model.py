import torch
import torch.nn as nn

class PredictiveCodingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_to_hidden=nn.Linear(28*28,64)
        self.activation=nn.ReLU()
        self.hidden_to_output=nn.Linear(64,5)

    
    def forward(self, x, return_hidden=False):
        x = torch.flatten(x, start_dim=1)
        h = self.activation(self.input_to_hidden(x))
        scores = self.hidden_to_output(h)
        if return_hidden:
            return h, scores
        return scores

    def prediction_errors(self,images,hidden,labels):
        x=torch.flatten(images,start_dim=1)
        predicted_hidden=self.activation(self.input_to_hidden(x))
        scores=self.hidden_to_output(hidden)
        targets=torch.nn.functional.one_hot(labels,num_classes=5).float()
        hidden_error=hidden-predicted_hidden
        output_error=targets-scores
        return hidden_error,output_error

    def energy(self,images,hidden,labels):
        hidden_error,output_error=self.prediction_errors(images,hidden,labels)
        hidden_energy=hidden_error.square().sum(dim=1)
        output_energy=output_error.square().sum(dim=1)
        return 0.5*(hidden_energy+output_energy).mean()

    def infer_hidden(self,images,labels,steps=10,step_size=0.1):
        with torch.no_grad():
            hidden, _ = self(images, return_hidden=True)
            for _ in range (steps):
                hidden_error, output_error= self.prediction_errors(images,hidden,labels)
                correction= output_error @ self.hidden_to_output.weight
                hidden=hidden+step_size*(correction-hidden_error)
                hidden=hidden.clamp(min=0.0)
        return hidden    

if __name__=="__main__":
    model=PredictiveCodingNet()
    images=torch.randn(4,1,28,28)
    hidden,scores= model(images,return_hidden=True)
    print("Hidden: ", hidden.shape)
    print("Scores: ",scores.shape)

    labels = torch.tensor([0, 1, 2, 3])

    hidden_error, output_error = model.prediction_errors(
    images, hidden, labels
    )

    print("Hidden error:", hidden_error.shape)
    print("Output error:", output_error.shape)

    initial_energy = model.energy(images, hidden, labels).item()

    inferred_hidden = model.infer_hidden(images, labels)

    final_energy = model.energy(images, inferred_hidden, labels).item()

    print("Initial energy:", initial_energy)
    print("Final energy:", final_energy)
    print("Energy decreased:", final_energy < initial_energy)