import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


CLASSES = ("cat", "dog")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_samples(root: Path, max_per_class: int | None = None) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for label, name in enumerate(CLASSES):
        class_dir = root / name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        files = sorted(p for p in class_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
        if max_per_class is not None:
            files = files[:max_per_class]
        for p in files:
            samples.append((p, label))
    return samples


def load_rgb(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except (OSError, UnidentifiedImageError):
        return None


def extract_hog_matrix(
    items: list[tuple[Path, int]],
    img_size: int = 128,
    pixels_per_cell: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    feats: list[np.ndarray] = []
    labels: list[int] = []
    resize_tfm = transforms.Resize((img_size, img_size))

    for path, y in items:
        img = load_rgb(path)
        if img is None:
            continue
        gray = np.asarray(resize_tfm(img).convert("L"), dtype=np.float32) / 255.0
        vec = hog(
            gray,
            orientations=9,
            pixels_per_cell=(pixels_per_cell, pixels_per_cell),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        feats.append(vec.astype(np.float32))
        labels.append(y)

    return np.vstack(feats), np.asarray(labels, dtype=np.int64)


def run_hog_svm(
    train_items: list[tuple[Path, int]],
    val_items: list[tuple[Path, int]],
    test_items: list[tuple[Path, int]],
) -> dict:
    t0 = time.perf_counter()
    X_tr, y_tr = extract_hog_matrix(train_items)
    X_va, y_va = extract_hog_matrix(val_items)
    X_te, y_te = extract_hog_matrix(test_items)

    best_c = 1.0
    best_val_acc = -1.0
    best_clf = None

    for c_val in (0.05, 0.1, 0.5, 1.0, 2.0):
        clf = make_pipeline(StandardScaler(), LinearSVC(C=c_val, max_iter=5000, random_state=42))
        clf.fit(X_tr, y_tr)
        val_acc = accuracy_score(y_va, clf.predict(X_va))
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = c_val
            best_clf = clf

    train_sec = time.perf_counter() - t0

    t_inf = time.perf_counter()
    preds = best_clf.predict(X_te)
    inf_ms_per_img = ((time.perf_counter() - t_inf) / max(len(y_te), 1)) * 1000.0

    return {
        "model": f"HOG+LinearSVC(C={best_c})",
        "val_acc": float(best_val_acc),
        "test_acc": float(accuracy_score(y_te, preds)),
        "test_macro_f1": float(f1_score(y_te, preds, average="macro")),
        "confusion_matrix": confusion_matrix(y_te, preds).tolist(),
        "train_sec": round(train_sec, 2),
        "inference_ms_per_img": round(inf_ms_per_img, 3),
        "report": classification_report(y_te, preds, target_names=list(CLASSES), digits=4),
    }


class PetDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], tfm: transforms.Compose):
        self.items = items
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, y = self.items[idx]
        img = load_rgb(path)
        if img is None:
            img = Image.new("RGB", (224, 224), (0, 0, 0))
        return self.tfm(img), y


def build_resnet18(num_classes: int = 2) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT
    net = models.resnet18(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net


@torch.no_grad()
def eval_cnn(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()
        ys.append(y.numpy())
        ps.append(preds)
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    return float(accuracy_score(y_true, y_pred)), y_true, y_pred


def run_finetuned_cnn(
    train_items: list[tuple[Path, int]],
    val_items: list[tuple[Path, int]],
    test_items: list[tuple[Path, int]],
    batch_size: int = 32,
    head_epochs: int = 3,
    ft_epochs: int = 5,
    save_path: Path = Path("resnet18_cv023.pt"),
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        norm,
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        norm,
    ])

    pin = device.type == "cuda"
    train_loader = DataLoader(PetDataset(train_items, train_tfm), batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin)
    val_loader = DataLoader(PetDataset(val_items, eval_tfm), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)
    test_loader = DataLoader(PetDataset(test_items, eval_tfm), batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin)

    model = build_resnet18(len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss()

    t0 = time.perf_counter()

    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)

    best_val_acc = -1.0
    for _ in range(head_epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        val_acc, _, _ = eval_cnn(model, val_loader, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)

    for name, param in model.named_parameters():
        param.requires_grad = name.startswith(("layer4.", "fc."))
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_epochs)

    for _ in range(ft_epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        sched.step()
        val_acc, _, _ = eval_cnn(model, val_loader, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)

    train_sec = time.perf_counter() - t0

    model.load_state_dict(torch.load(save_path, map_location=device))
    t_inf = time.perf_counter()
    _, y_true, y_pred = eval_cnn(model, test_loader, device)
    inf_ms_per_img = ((time.perf_counter() - t_inf) / max(len(y_true), 1)) * 1000.0

    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    return {
        "model": f"FineTuned-ResNet18({device.type})",
        "params_m": round(params_m, 2),
        "val_acc": float(best_val_acc),
        "test_acc": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "train_sec": round(train_sec, 2),
        "inference_ms_per_img": round(inf_ms_per_img, 3),
        "report": classification_report(y_true, y_pred, target_names=list(CLASSES), digits=4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder containing cat/ and dog/ subfolders")
    parser.add_argument("--max-per-class", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results_cv023.json"))
    args = parser.parse_args()

    set_seed(args.seed)
    samples = collect_samples(args.data_dir, args.max_per_class)
    labels = [y for _, y in samples]

    train_val, test_items = train_test_split(samples, test_size=0.15, stratify=labels, random_state=args.seed)
    tv_labels = [y for _, y in train_val]
    train_items, val_items = train_test_split(train_val, test_size=0.1765, stratify=tv_labels, random_state=args.seed)

    hog_res = run_hog_svm(train_items, val_items, test_items)
    cnn_res = run_finetuned_cnn(train_items, val_items, test_items)

    summary = {"hog_svm": hog_res, "cnn": cnn_res}
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for k, r in summary.items():
        print(f"=== {k}: {r['model']} ===")
        print(f"Val Acc: {r['val_acc']:.4f} | Test Acc: {r['test_acc']:.4f} | Macro F1: {r['test_macro_f1']:.4f}")
        print(f"Train time: {r['train_sec']}s | Inference: {r['inference_ms_per_img']} ms/img")
        print(r["report"])


if __name__ == "__main__":
    main()
