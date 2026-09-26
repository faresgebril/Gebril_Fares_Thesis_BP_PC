import torch
import torch.nn as nn
from backprop_model import BackpropNet
from load_data import train_loader, val_loader
from pathlib import Path

torch.manual_seed(99)
model= BackpropNet()
Path("models").mkdir(exist_ok=True)
loss_fn = nn.CrossEntropyLoss()
optimizer =torch.optim.SGD(model.parameters(),lr=0.01)

for epoch in range(5):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        assert labels.min().item()>=0
        assert labels.max().item()< 5
        optimizer.zero_grad()
        scores=model(images)
        loss=loss_fn(scores,labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Epoch {epoch + 1}, Loss: {epoch_loss:.4f}")

    correct = 0
    total = 0
    model.eval()
    val_running_loss=0.0
    with torch.no_grad():
        for images,labels in val_loader:
            scores=model(images)
            loss=loss_fn(scores,labels)
            val_running_loss+= loss.item()*images.size(0)
            predictions = scores.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    accuracy = correct / total * 100
    print(f"Validation Accuracy: {accuracy:.2f}%")
    val_loss= val_running_loss/len(val_loader.dataset)
    print(f"validation loss:{val_loss:.4f}")
torch.save(model.state_dict(), "models/backprop_mnist_0_4_10out_seed99.pth")
print("Saved model to models/backprop_mnist_0_4_10out_seed99.pth")