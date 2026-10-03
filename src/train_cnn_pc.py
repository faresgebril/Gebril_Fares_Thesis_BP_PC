import torch
from pathlib import Path
from cnn_pc_model import CNNPCNetwork
from load_data import train_loader, val_loader

torch.manual_seed(99)

model = CNNPCNetwork()

Path("models").mkdir(exist_ok=True)

for epoch in range(5):
    model.train()
    running_energy = 0.0

    for images, labels in train_loader:
        model.initialize_states(images, labels)
        model.infer()

        energy = model.energy()

        model.learn(learning_rate=0.001)

        running_energy += energy.item() * images.size(0)

    epoch_energy = running_energy / len(train_loader.dataset)

    print(
        f"Epoch {epoch + 1}, "
        f"Training energy: {epoch_energy:.4f}"
    )

model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        scores = model(images)
        predictions = scores.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total * 100

print(f"Validation accuracy: {accuracy:.2f}%")

torch.save(
    model.state_dict(),
    "models/cnn_pc_mnist_0_4_10out_seed99.pth"
)

print("CNN PC model saved")