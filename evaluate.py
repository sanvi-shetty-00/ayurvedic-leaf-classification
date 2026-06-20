# evaluate_test.py
import os, json
from pathlib import Path
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import timm

from train import ArcMarginProduct  # reuse ArcFace head

CKPT_PATH = os.path.join("outputs_cpu_arcface", "best_cpu_arcface.pth")  # change if needed
TEST_FILE = "splits/test.txt"  # frozen, dedupe-aware test split recommended

class TestDataset(Dataset):
    def __init__(self, list_file, class_to_idx, img_size):
        lines = Path(list_file).read_text(encoding="utf-8").splitlines()
        items = [line.strip().split("|", 1) for line in lines if line.strip()]
        self.paths = [Path(p) for _, p in items]
        self.labels = [class_to_idx[c] for c, _ in items]
        self.tf = T.Compose([
            T.Resize(int(img_size*1.05)),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
        ])
    def __len__(self): return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.tf(img), self.labels[idx]

def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ckpt["cfg"]; c2i = ckpt["class_to_idx"]
    i2c = {v:k for k,v in c2i.items()}
    # Backbone (feature extractor) + BN + Dropout to match training
    backbone = timm.create_model(cfg["model_name"], pretrained=False, num_classes=0, global_pool='avg')
    bn = nn.BatchNorm1d(backbone.num_features, eps=1e-5, momentum=0.1)
    drop = nn.Dropout(0.2)
    head = ArcMarginProduct(backbone.num_features, len(c2i), s=cfg["arcface_s"], m=cfg["arcface_m"])
    class Wrapper(nn.Module):
        def __init__(self): super().__init__(); self.backbone=backbone; self.bn=bn; self.drop=drop; self.head=head
        def forward(self, x):
            f = self.backbone(x)
            f = self.drop(self.bn(f))
            # labels=None => ArcFace head applies no margin => normal logits
            return self.head(f, labels=None)
    model = Wrapper()
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, c2i, i2c

def plot_and_save_confusion_matrix(cm, class_names, out_path, title="Confusion Matrix (Test)"):
    import numpy as np
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.colorbar()
    # Optional: add tick labels (can be crowded for 40 classes)
    # plt.xticks(ticks=np.arange(len(class_names)), labels=class_names, rotation=90, fontsize=7)
    # plt.yticks(ticks=np.arange(len(class_names)), labels=class_names, fontsize=7)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    # Load saved mapping (UTF-8)
    with open(os.path.join("outputs_cpu_arcface", "class_to_idx.json"), "r", encoding="utf-8") as f:
        c2i = json.load(f)
    i2c = {v:k for k,v in c2i.items()}

    model, cfg, _, _ = load_model(CKPT_PATH)

    ds = TestDataset(TEST_FILE, c2i, img_size=cfg["img_size"])
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    all_preds, all_labels = [], []

    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb)
            preds = logits.argmax(1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(yb.cpu().tolist())

    acc = accuracy_score(all_labels, all_preds)
    print(f"\n✅ Test accuracy: {acc:.4f}\n")

    # Detailed report
    target_names = [i2c[i] for i in range(len(i2c))]
    print(classification_report(all_labels, all_preds, target_names=target_names, digits=3))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(i2c))))
    out_png = os.path.join("outputs_cpu_arcface", "cm_test_arcface.png")
    plot_and_save_confusion_matrix(cm, target_names, out_png)
    print("Saved confusion matrix to:", out_png)

if __name__ == "__main__":
    main()
