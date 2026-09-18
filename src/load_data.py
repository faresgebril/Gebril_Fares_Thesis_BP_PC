from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split
import torch
from backprop_model import BackpropNet
import torch.nn as nn

transform= transforms.ToTensor()

dataset=datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

familiar_indices=[
    i for i, label in enumerate(dataset.targets)
    if label<5
]
familiar_dataset=Subset(dataset,familiar_indices)
train_size= int(0.9*len(familiar_dataset))
val_size=len(familiar_dataset)-train_size

train_dataset, val_dataset = random_split(
    familiar_dataset,
    [train_size,val_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader=DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True
)

val_loader= DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False
)

unfamiliar_indices = [
    i for i, label in enumerate(dataset.targets)
    if label >= 5
]

unfamiliar_dataset = Subset(dataset, unfamiliar_indices)

ood_val_loader = DataLoader(
    unfamiliar_dataset,
    batch_size=4,
    shuffle=False
)

if __name__ == "__main__":
    images, labels=next(iter(train_loader))
    print(images.shape)
    print(labels)

    model=BackpropNet()
    scores=model(images)
    predictions=scores.argmax(dim=1)
    print("Scores Shape: ", scores.shape)
    print("Predictions: ",predictions)
    print("Correct labels: ",labels)

    loss_fn=nn.CrossEntropyLoss()
    loss=loss_fn(scores,labels)
    print("Loss: ",loss.item())

    images, labels = next(iter(ood_val_loader))
    
    print("OOD images:", images.shape)
    print("OOD labels:", labels)
    print("All unfamiliar:", bool((labels >= 5).all()))

