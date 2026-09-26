import torch
from backprop_model import BackpropNet
from load_data import val_loader, ood_val_loader
import torch.nn as nn

model=BackpropNet()

saved_weights=torch.load(
 "models/backprop_mnist_0_4_10out_seed99.pth",
 weights_only=True
)

model.load_state_dict(saved_weights)
model.eval()
loss_fn=nn.CrossEntropyLoss()
val_running_loss=0.0
correct=0
total=0
counts = torch.zeros(5, 10, dtype=torch.int64)
with torch.no_grad():
    for images,labels in val_loader:
        scores=model(images)
        loss=loss_fn(scores,labels)
        val_running_loss+= loss.item()*images.size(0)
        predictions=scores.argmax(dim=1)
        correct+=(predictions==labels).sum().item()
        total+=labels.size(0)
    for images, labels in ood_val_loader:
        scores = model(images)
        predictions = scores.argmax(dim=1)

        for label, prediction in zip(labels, predictions):
            counts[label.item() - 5, prediction.item()] += 1

print("Winning neuron:")
print(counts)
val_loss=val_running_loss/total
accuracy=correct/total*100
print(f"Validation loss: {val_loss:.4f}")
print(f"Validation accuracy: {accuracy:.2f}%")
print("Model Loaded Successs")