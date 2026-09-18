import torch
from predictive_coding_model import PredictiveCodingNet
from load_data import val_loader
import torch.nn as nn

model = PredictiveCodingNet()

saved_weights=torch.load(
    "models/predictive_coding_mnist_0_4.pth",
    weights_only=True
)

model.load_state_dict(saved_weights)
model.eval()
loss_fn=nn.CrossEntropyLoss()
val_running_loss=0.0
correct=0
total=0
with torch.no_grad():
    for images,labels in val_loader:
        scores=model(images)
        loss=loss_fn(scores,labels)
        val_running_loss+= loss.item()*images.size(0)
        predictions=scores.argmax(dim=1)
        correct+=(predictions==labels).sum().item()
        total+=labels.size(0)
val_loss=val_running_loss/total
accuracy=correct/total*100
print(f"Validation loss: {val_loss:.4f}")
print(f"Validation accuracy: {accuracy:.2f}%")
print("Model Loaded Successs")