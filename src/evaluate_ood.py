import torch
from backprop_model import BackpropNet
from predictive_coding_model import PredictiveCodingNet
from load_data import val_loader, ood_val_loader
from sklearn.metrics import roc_auc_score

bp = BackpropNet()
bp.load_state_dict(
    torch.load(
        "models/backprop_mnist_0_4.pth",
        weights_only=True
    )
)
bp.eval()

pc = PredictiveCodingNet()
pc.load_state_dict(
    torch.load(
        "models/predictive_coding_mnist_0_4.pth",
        weights_only=True
    )
)
pc.eval()


def get_ood_scores(model, loader):
    model.eval()
    all_scores = []

    with torch.no_grad():
        for images, _ in loader:
            scores = model(images)

            probabilities = torch.softmax(scores, dim=1)
            confidence = probabilities.max(dim=1).values

            unfamiliarity = 1 - confidence
            all_scores.append(unfamiliarity)

    return torch.cat(all_scores)


for name, model in [
    ("Backpropagation", bp),
    ("Predictive Coding", pc)
]:
    familiar = get_ood_scores(model, val_loader)
    unfamiliar = get_ood_scores(model, ood_val_loader)

    labels = [0] * len(familiar) + [1] * len(unfamiliar)
    all_scores = torch.cat([familiar, unfamiliar]).numpy()

    auc = roc_auc_score(labels, all_scores)

    print(f"\n{name}")
    print(f"Familiar mean: {familiar.mean().item():.4f}")
    print(f"Unfamiliar mean: {unfamiliar.mean().item():.4f}")
    print(f"AUROC: {auc:.4f}")