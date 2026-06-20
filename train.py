# train_cpu_arcface.py
import os, json, time, random, math
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
import timm

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
seed_everything(42)

CFG = {
    "img_size": 256,                 # CPU friendly (fine-tune at 320 later if needed)
    "model_name": "efficientnet_b0",
    "batch_size": 8,
    "epochs": 50,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "num_workers": 2,
    "freeze_first": 2,               # warmup of ArcFace head
    "train_file": "splits/train.txt",
    "val_file": "splits/val.txt",
    "output_dir": "outputs_cpu_arcface",
    "arcface_s": 30.0,
    "arcface_m": 0.30,
    "easy_margin": False
}
os.makedirs(CFG["output_dir"], exist_ok=True)

class LeafDataset(Dataset):
    def __init__(self, list_file, class_to_idx=None, is_train=True, img_size=256):
        lines = Path(list_file).read_text(encoding="utf-8").splitlines()
        items = [line.strip().split("|", 1) for line in lines if line.strip()]
        self.paths = [Path(p) for _, p in items]
        labels     = [c for c, _ in items]
        if class_to_idx is None:
            classes = sorted(list(set(labels)))
            self.class_to_idx = {c:i for i,c in enumerate(classes)}
        else:
            self.class_to_idx = class_to_idx
        self.labels = [self.class_to_idx[c] for c in labels]
        self.is_train = is_train
        if is_train:
            self.tf = T.Compose([
                T.RandomResizedCrop(img_size, scale=(0.90, 1.0), ratio=(0.95, 1.05)),
                T.RandomHorizontalFlip(0.5),
                T.RandomVerticalFlip(0.1),
                T.ColorJitter(0.10, 0.10, 0.10, 0.05),
                T.RandomAutocontrast(0.2),
                T.ToTensor(),
                T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
            ])
        else:
            self.tf = T.Compose([
                T.Resize(int(img_size*1.05)),
                T.CenterCrop(img_size),
                T.ToTensor(),
                T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
            ])
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        x = self.tf(img)
        y = self.labels[idx]
        return x, y, str(self.paths[idx])

def collate_fn(batch):
    xs, ys, ps = zip(*batch)
    return torch.stack(xs), torch.tensor(ys), list(ps)

class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.30, easy_margin=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s; self.m = m; self.easy_margin = easy_margin
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.cos_m = math.cos(m); self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m); self.mm = math.sin(math.pi - m) * m
    def forward(self, emb, labels=None):
        emb = F.normalize(emb, p=2, dim=1)
        W = F.normalize(self.weight, p=2, dim=1)
        cosine = F.linear(emb, W)
        if labels is None:
            return cosine * self.s
        sine = torch.sqrt(torch.clamp(1.0 - cosine**2, min=1e-9))
        phi = cosine * self.cos_m - sine * self.sin_m
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1,1), 1.0)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        return logits * self.s

class EffNetArcFace(nn.Module):
    def __init__(self, backbone_name, num_classes):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, global_pool='avg')
        embed_dim = self.backbone.num_features
        self.bn = nn.BatchNorm1d(embed_dim, eps=1e-5, momentum=0.1)
        self.drop = nn.Dropout(0.2)
        self.head = ArcMarginProduct(embed_dim, num_classes, s=CFG["arcface_s"], m=CFG["arcface_m"], easy_margin=CFG["easy_margin"])
    def forward(self, x, labels=None):
        feat = self.backbone(x)
        feat = self.drop(self.bn(feat))
        return self.head(feat, labels)

def set_backbone_grad(model: EffNetArcFace, enable: bool):
    for p in model.backbone.parameters():
        p.requires_grad = enable
    for p in model.bn.parameters(): p.requires_grad = True
    for p in model.head.parameters(): p.requires_grad = True

def main():
    device = "cpu"

    train_ds = LeafDataset(CFG["train_file"], is_train=True,  img_size=CFG["img_size"])
    val_ds   = LeafDataset(CFG["val_file"],   class_to_idx=train_ds.class_to_idx, is_train=False, img_size=CFG["img_size"])
    num_classes = len(train_ds.class_to_idx)

    # Save mapping in UTF-8
    with open(os.path.join(CFG["output_dir"], "class_to_idx.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(train_ds.class_to_idx, f, indent=2, ensure_ascii=False)

    # Weighted sampling to balance classes
    counts = np.bincount(train_ds.labels)
    weights = 1.0 / np.clip(counts, 1, None)
    sample_weights = [weights[y] for y in train_ds.labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=CFG["batch_size"], sampler=sampler,
                              num_workers=CFG["num_workers"], collate_fn=collate_fn)
    val_loader   = DataLoader(val_ds, batch_size=CFG["batch_size"], shuffle=False,
                              num_workers=CFG["num_workers"], collate_fn=collate_fn)

    model = EffNetArcFace(CFG["model_name"], num_classes=num_classes).to(device)
    set_backbone_grad(model, False)  # warmup head

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    print("Training on CPU…")

    for epoch in range(1, CFG["epochs"]+1):
        t0 = time.time()
        model.train()

        # unfreeze after warmup
        if epoch == CFG["freeze_first"] + 1:
            set_backbone_grad(model, True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])

        # Train
        tr_correct, tr_total, tr_loss = 0, 0, 0.0
        for xb, yb, _ in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb, labels=yb)   # ArcFace margin applied
            loss = criterion(logits, yb)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            tr_loss += loss.item() * xb.size(0)
            preds = logits.argmax(1)
            tr_correct += (preds == yb).sum().item()
            tr_total += xb.size(0)
        scheduler.step()
        tr_acc = tr_correct / tr_total

        # Validate (no margin for eval)
        model.eval()
        va_correct, va_total, va_loss = 0, 0, 0.0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb, _ in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb, labels=None)  # inference-style
                loss = criterion(logits, yb)
                va_loss += loss.item() * xb.size(0)
                preds = logits.argmax(1)
                va_correct += (preds == yb).sum().item()
                va_total += xb.size(0)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(yb.cpu().tolist())
        va_acc = va_correct / va_total

        print(f"Epoch {epoch:02d}/{CFG['epochs']} | train_acc {tr_acc:.3f} | val_acc {va_acc:.3f} | time {time.time()-t0:.1f}s")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"model": model.state_dict(), "cfg": CFG, "class_to_idx": train_ds.class_to_idx},
                       os.path.join(CFG["output_dir"], "best_cpu_arcface.pth"))
            print("  ↳ saved best_cpu_arcface.pth")

    # Final report (last epoch)
    idx_to_class = {v:k for k,v in train_ds.class_to_idx.items()}
    print("\nValidation classification report (last epoch):")
    print(classification_report(all_labels, all_preds,
          target_names=[idx_to_class[i] for i in range(len(idx_to_class))], digits=3))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(idx_to_class))))
    plt.figure(figsize=(10,10))
    plt.imshow(cm, cmap="Blues"); plt.title("Confusion Matrix (Val)")
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.colorbar(); plt.tight_layout()
    plt.savefig(os.path.join(CFG["output_dir"], "cm_val_arcface.png"))
    print("Saved:", os.path.join(CFG["output_dir"], "cm_val_arcface.png"))

if __name__ == "__main__":
    main()