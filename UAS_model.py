import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, concatenate_datasets
from sklearn.model_selection import train_test_split
from copy import deepcopy


# DEVICE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# DATASET (HuggingFace)

ds = load_dataset("kannanwisen/Indian-Traffic-Sign-Classification")

full = concatenate_datasets([
    ds["train"]
])

# Split train / val
indices = list(range(len(full)))
train_idx, val_idx = train_test_split(
    indices,
    test_size=0.2,
    shuffle=True,
    random_state=42
)

# TRANSFORM

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# CUSTOM DATASET WRAPPER

class HFSignsDataset(Dataset):
    def __init__(self, hf_dataset, indices, transform=None):
        self.ds = hf_dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        item = self.ds[real_idx]

        image = item["image"]      # PIL
        label = item["label"]

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label).long()


train_dataset = HFSignsDataset(full, train_idx, transform)
val_dataset   = HFSignsDataset(full, val_idx, transform)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False)

num_classes = len(set(full["label"]))
print("Num classes:", num_classes)

# MODEL — RESNET50

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

# Freeze semua dulu
for p in model.parameters():
    p.requires_grad = False

# Fine-tune layer4 + FC
for name, p in model.named_parameters():
    if "layer4" in name or "fc" in name:
        p.requires_grad = True

model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, num_classes)
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3
)

# SCHEDULER

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.3,
    patience=2,
    verbose=True
)

# EARLY STOPPING

best_val_loss = float("inf")
wait = 0
patience = 5
best_model = deepcopy(model.state_dict())

# TRAINING LOOP

EPOCHS = 30

for epoch in range(EPOCHS):
    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    for phase, loader in [("train", train_loader), ("val", val_loader)]:
        if phase == "train":
            model.train()
        else:
            model.eval()

        loss_sum = 0
        correct = 0

        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()

            with torch.set_grad_enabled(phase == "train"):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                preds = outputs.argmax(1)

                if phase == "train":
                    loss.backward()
                    optimizer.step()

            loss_sum += loss.item() * imgs.size(0)
            correct += (preds == labels).sum().item()

        epoch_loss = loss_sum / len(loader.dataset)
        epoch_acc = correct / len(loader.dataset)

        print(f"{phase} | loss: {epoch_loss:.4f} | acc: {epoch_acc:.4f}")

        # VALIDATION CHECK
        if phase == "val":
            scheduler.step(epoch_loss)

            if epoch_loss < best_val_loss:
                print("✓ validation improved — saving best model")
                best_val_loss = epoch_loss
                wait = 0
                best_model = deepcopy(model.state_dict())
            else:
                wait += 1
                print(f"No improvement ({wait}/{patience})")

    # EARLY STOPPING
    if wait >= patience:
        print("\n Early stopping triggered.")
        break

# Load best weights
model.load_state_dict(best_model)

# SAVE MODEL
torch.save(model.state_dict(), "resnet50_roadsigns.pth")
print("Saved -> resnet50_roadsigns.pth")
