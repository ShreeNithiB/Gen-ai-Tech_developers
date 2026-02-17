# train.py
import os
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score
from utils import load_image, build_input_from_rgb_and_fft

# ✅ Added tif/tiff support here
ALLOWED_EXT = [".jpg", ".jpeg", ".png", ".tif", ".tiff"]

class ImageFolderCustom(Dataset):
    def __init__(self, root_dir, mode="rgb", transform=None, target_size=(224,224)):
        self.samples = []
        root_dir = Path(root_dir)
        classes = sorted([d.name for d in root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {c:i for i,c in enumerate(classes)}
        for c in classes:
            for p in (root_dir / c).glob("*"):
                if p.suffix.lower() in ALLOWED_EXT:
                    self.samples.append((str(p), self.class_to_idx[c]))
        self.mode = mode
        self.transform = transform
        self.target_size = target_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img_np = load_image(path, target_size=self.target_size)

        if self.mode == "rgb":
            img = Image.fromarray(img_np)
            if self.transform:
                img = self.transform(img)
        else:
            fused = build_input_from_rgb_and_fft(img_np)
            img = Image.fromarray(fused)
            if self.transform:
                img = self.transform(img)

        return img, label

def make_model(num_classes=2, pretrained=True):
    model = models.resnet50(pretrained=pretrained)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def train_epoch(model, loader, opt, loss_fn, device):
    model.train()
    losses, preds, targets = [], [], []
    for xb, yb in tqdm(loader, desc="train", leave=False):
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        loss = loss_fn(out, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        preds.extend(torch.argmax(out, dim=1).cpu().numpy().tolist())
        targets.extend(yb.cpu().numpy().tolist())
    return np.mean(losses), accuracy_score(targets, preds)

def eval_epoch(model, loader, loss_fn, device):
    model.eval()
    losses, preds, targets = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = loss_fn(out, yb)
            losses.append(loss.item())
            preds.extend(torch.argmax(out, dim=1).cpu().numpy().tolist())
            targets.extend(yb.cpu().numpy().tolist())
    return np.mean(losses), accuracy_score(targets, preds)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default="checkpoints/best.pt")
    parser.add_argument("--mode", choices=["rgb","fft"], default="rgb")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    train_ds = ImageFolderCustom(os.path.join(args.data_dir,"train"), mode=args.mode, transform=train_tf)
    val_ds = ImageFolderCustom(os.path.join(args.data_dir,"val"), mode=args.mode, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=4)

    model = make_model().to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    for epoch in range(1, args.epochs+1):
        train_loss, train_acc = train_epoch(model, train_loader, opt, loss_fn, device)
        val_loss, val_acc = eval_epoch(model, val_loader, loss_fn, device)

        print(f"Epoch {epoch} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model_state": model.state_dict(), "args": vars(args)}, args.out)
            print("Saved best ->", args.out)

if __name__ == "__main__":
    main()
