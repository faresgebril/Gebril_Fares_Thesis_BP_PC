import torch
from load_data import train_loader, val_loader
from predictive_coding_model import PredictiveCodingNet
from pathlib import Path

torch.manual_seed(42)
model= PredictiveCodingNet()
optimizer=torch.optim.SGD(model.parameters(),lr=0.01)
for epoch in range(5):
    print(f"Epoch {epoch + 1}")
    model.train()
    running_energy=0.0
    for images,labels in train_loader:
        hidden=model.infer_hidden(images,labels)
        optimizer.zero_grad()
        energy=model.energy(images,hidden,labels)
        energy.backward()
        optimizer.step()
        running_energy+=energy.item()*images.size(0)

    epoch_energy=running_energy/len(train_loader.dataset)    
    print(f"Training energy: {epoch_energy:.4f}")

    model.eval()
    loss_fn=torch.nn.CrossEntropyLoss()
    correct=0
    total=0
    val_running_loss=0.0
    with torch.no_grad():
        for images,labels in val_loader:
            scores=model(images)
            predictions=scores.argmax(dim=1)
            correct+=(predictions==labels).sum().item()
            total+=labels.size(0)
            loss=loss_fn(scores,labels)
            val_running_loss+=loss.item()*images.size(0)
    accuracy=correct/total*100
    val_loss=val_running_loss/total
    print(f"Validation accuracy: {accuracy:.2f}%")
    print(f"Validation loss: {val_loss:.4f}")

Path("models").mkdir(exist_ok=True)
torch.save(
    model.state_dict(),
    "models/predictive_coding_mnist_0_4.pth")
print("Predictive Coding model saved")