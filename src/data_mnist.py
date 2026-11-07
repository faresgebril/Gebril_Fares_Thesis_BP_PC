# MNIST split: digits 0–4 familiar, 5–9 unseen.
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, random_split
import torch


transform= transforms.ToTensor()

dataset=datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transform
)

# Familiar digits 0–4: 90 % train / 10 % validation (split seed 42)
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

# Unseen digits 5–9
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
