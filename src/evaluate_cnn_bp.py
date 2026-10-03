import torch
from cnn_bp_model import CNNBackprop
from load_data import val_loader, ood_val_loader

model=CNNBackprop()
saved_weights=torch.load(
     "models/cnn_mnist_0_4_10out_seed123.pth",
     weights_only=True
)
model.load_state_dict(saved_weights)
model.eval()
correct=0
total=0
counts=torch.zeros(5,10,dtype=torch.int64)
with torch.no_grad():
    for images,labels in val_loader:
        scores=model(images)
        predictions=scores.argmax(dim=1)
        correct+=(predictions==labels).sum().item()
        total+=labels.size(0)
    for images,labels in ood_val_loader:
        scores=model(images)
        predictions=scores.argmax(dim=1)
        for label,prediction in zip(labels,predictions):
            counts[label.item()-5,prediction.item()]+=1

accuracy = correct / total * 100

print("CNN familiar validation accuracy:")
print(f"{accuracy:.2f}%")

print("\nWinning neurons for unseen digits 5-9:")
print(counts)