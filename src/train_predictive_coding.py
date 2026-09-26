import torch
from load_data import train_loader
from predictive_coding_model import PCNetwork
from pathlib import Path

torch.manual_seed(99)
model=PCNetwork()

for epoch in range(5):
    print(f"Epoch {epoch + 1}")
    model.train()
    running_energy=0.0
    for images, labels in train_loader:
        model.initialize_states(images, labels)
        model.infer()
        energy = model.energy()
        model.learn()

        running_energy += energy.item() * images.size(0)

    epoch_energy=running_energy/len(train_loader.dataset)    
    print(f"Training energy: {epoch_energy:.4f}")

    

Path("models").mkdir(exist_ok=True)
torch.save(
    model.state_dict(),
    "models/predictive_coding_mnist_0_4_10out_seed99.pth")
print("Predictive Coding model saved")