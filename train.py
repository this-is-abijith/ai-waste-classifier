import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from model import build_model, CLASS_NAMES

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_DIR    = 'dataset'          # path to TrashNet extracted folder
BATCH_SIZE  = 32
EPOCHS      = 15
LR          = 1e-3
VAL_SPLIT   = 0.2
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SAVE_PATH   = 'waste_model.pth'
# ──────────────────────────────────────────────────────────────────────────────


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


def load_data():
    train_tf, val_tf = get_transforms()

    full_dataset = datasets.ImageFolder(DATA_DIR, transform=train_tf)
    val_size     = int(len(full_dataset) * VAL_SPLIT)
    train_size   = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    # Apply val transform to val split
    val_ds.dataset = datasets.ImageFolder(DATA_DIR, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=2, pin_memory=True)

    print(f"Train: {train_size} | Val: {val_size}")
    print(f"Classes: {full_dataset.classes}")
    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    # Unfreeze FC only
    for param in model.fc.parameters():
        param.requires_grad = True

    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct  += preds.eq(labels).sum().item()
        total    += labels.size(0)

    return running_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    running_loss, all_preds, all_labels = 0.0, [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    n = len(all_labels)
    acc  = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    rec  = recall_score(all_labels,   all_preds, average='weighted', zero_division=0)
    return running_loss / n, acc, prec, rec, all_preds, all_labels


def plot_confusion_matrix(labels, preds):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.close()
    print("Saved confusion_matrix.png")


def plot_curves(train_losses, val_losses, train_accs, val_accs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)

    axes[0].plot(epochs, train_losses, label='Train')
    axes[0].plot(epochs, val_losses,   label='Val')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()

    axes[1].plot(epochs, train_accs, label='Train')
    axes[1].plot(epochs, val_accs,   label='Val')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150)
    plt.close()
    print("Saved training_curves.png")


def main():
    train_loader, val_loader = load_data()

    model     = build_model(num_classes=len(CLASS_NAMES), pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.fc.parameters(), lr=LR)
    scheduler = StepLR(optimizer, step_size=5, gamma=0.5)

    best_acc = 0.0
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    for epoch in range(1, EPOCHS + 1):
        t_loss, t_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        v_loss, v_acc, v_prec, v_rec, preds, labels = evaluate(
            model, val_loader, criterion
        )
        scheduler.step()

        train_losses.append(t_loss)
        val_losses.append(v_loss)
        train_accs.append(t_acc)
        val_accs.append(v_acc)

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {t_loss:.4f} Acc: {t_acc:.4f} | "
              f"Val Loss: {v_loss:.4f} Acc: {v_acc:.4f} "
              f"Prec: {v_prec:.4f} Rec: {v_rec:.4f}")

        if v_acc > best_acc:
            best_acc = v_acc
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  --> Saved best model (val acc: {best_acc:.4f})")

    print(f"\nTraining complete. Best Val Accuracy: {best_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=CLASS_NAMES))

    plot_confusion_matrix(labels, preds)
    plot_curves(train_losses, val_losses, train_accs, val_accs)


if __name__ == '__main__':
    main()
