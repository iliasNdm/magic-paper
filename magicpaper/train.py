"""Entrainement du CNN 16 classes (CPU).

Usage :
    python -m magicpaper.train --epochs 15 --per-class 1400
    python -m magicpaper.train --extra data/handwriting   # reentrainement perso
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .charts import (confusion_matrix, plot_confusion, plot_history,
                     plot_per_class_accuracy, save_history)
from .config import CLASSES, DATA_DIR, MODEL_PATH, REPORTS_DIR
from .datasets import build_dataset, save_npz
from .model import SmallCNN, count_parameters, save_model


def to_tensor(x: np.ndarray) -> torch.Tensor:
    """uint8 (N,28,28) -> float32 (N,1,28,28) normalise dans [0,1]."""
    t = torch.from_numpy(x).float().div_(255.0).unsqueeze(1)
    return t


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             criterion: nn.Module) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    preds_all, trues_all = [], []
    for xb, yb in loader:
        out = model(xb)
        loss = criterion(out, yb)
        loss_sum += float(loss) * len(yb)
        pred = out.argmax(1)
        correct += int((pred == yb).sum())
        total += len(yb)
        preds_all.append(pred.numpy())
        trues_all.append(yb.numpy())
    return (loss_sum / max(total, 1), correct / max(total, 1),
            np.concatenate(trues_all), np.concatenate(preds_all))


def train(epochs: int = 15, per_class: int = 1400, batch_size: int = 128,
          lr: float = 1.5e-3, seed: int = 0, extra_dir: str | None = None,
          use_hasy: bool = True, use_mnist: bool = True,
          out_path: str = MODEL_PATH, threads: int = 0,
          cache: str | None = None,
          report_dir: str | None = None) -> Dict:
    """Entraine le modele.

    `report_dir` et `cache` permettent d'isoler un entrainement d'essai :
    sans cela, un petit entrainement de verification ecraserait les
    graphiques et le jeu de donnees de l'entrainement de reference.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if threads > 0:
        torch.set_num_threads(threads)

    t0 = time.time()
    if report_dir is None and os.path.abspath(out_path) != os.path.abspath(MODEL_PATH):
        # un entrainement qui ecrit ailleurs que le modele de reference est un
        # essai : il ne doit pas ecraser les graphiques de reference
        name = os.path.splitext(os.path.basename(out_path))[0]
        report_dir = os.path.join(REPORTS_DIR, f"essai_{name}")
    reports = report_dir or REPORTS_DIR
    os.makedirs(reports, exist_ok=True)
    if cache is None:
        cache = os.path.join(
            DATA_DIR, "dataset.npz" if reports == REPORTS_DIR
            else f"dataset_{os.path.basename(reports)}.npz")
    bundle = build_dataset(per_class=per_class, use_hasy=use_hasy,
                           use_mnist=use_mnist, extra_dir=extra_dir, seed=seed)
    save_npz(bundle, cache)
    prep_s = time.time() - t0

    train_ds = TensorDataset(to_tensor(bundle.train_x),
                             torch.from_numpy(bundle.train_y))
    val_ds = TensorDataset(to_tensor(bundle.val_x),
                           torch.from_numpy(bundle.val_y))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    model = SmallCNN()
    n_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_loader))

    history: Dict[str, List[float]] = {"train_loss": [], "train_acc": [],
                                       "val_loss": [], "val_acc": []}
    best_acc = 0.0
    best_state = None
    print(f"[train] {n_params} parametres, {len(train_ds)} exemples "
          f"d'entrainement, {len(val_ds)} de validation")

    t_train = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for xb, yb in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(yb)
            correct += int((out.argmax(1) == yb).sum())
            total += len(yb)
        tr_loss, tr_acc = loss_sum / total, correct / total
        va_loss, va_acc, y_true, y_pred = evaluate(model, val_loader, criterion)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        flag = ""
        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            flag = "  <- meilleur"
        print(f"  epoque {epoch:2d}/{epochs}  "
              f"perte {tr_loss:.4f}/{va_loss:.4f}  "
              f"exactitude {tr_acc*100:5.2f}%/{va_acc*100:5.2f}%{flag}")
    train_s = time.time() - t_train

    if best_state is not None:
        model.load_state_dict(best_state)
    va_loss, va_acc, y_true, y_pred = evaluate(model, val_loader, criterion)

    cm = confusion_matrix(y_true, y_pred)
    plot_history(history, os.path.join(reports, "training_curves.png"))
    plot_confusion(cm, os.path.join(reports, "confusion_matrix.png"))
    plot_per_class_accuracy(cm,
                            os.path.join(reports, "per_class_accuracy.png"))
    save_history(history, os.path.join(reports, "history.json"))
    np.savetxt(os.path.join(reports, "confusion_matrix.csv"), cm,
               fmt="%d", delimiter=",")

    meta = {
        "classes": CLASSES,
        "val_accuracy": va_acc,
        "val_loss": va_loss,
        "epochs": epochs,
        "per_class": per_class,
        "params": n_params,
        "prepare_seconds": round(prep_s, 1),
        "train_seconds": round(train_s, 1),
        "sources": {k: v for k, v in bundle.sources.items()},
        "n_train": int(len(bundle.train_y)),
        "n_val": int(len(bundle.val_y)),
    }
    save_model(model, out_path, meta)
    with open(os.path.join(reports, "train_meta.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)

    per_class_acc = np.divide(np.diag(cm), np.maximum(cm.sum(axis=1), 1))
    print(f"\n[train] exactitude validation : {va_acc*100:.2f} %")
    print("[train] par classe :")
    for c, a, n in zip(CLASSES, per_class_acc, cm.sum(axis=1)):
        print(f"   {c!r:5s} {a*100:6.2f} %   ({int(n)} exemples)")
    print(f"[train] modele ecrit : {out_path}")
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Entrainement Magic Paper")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--per-class", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", type=str, default=None,
                    help="dossier d'images manuscrites personnelles")
    ap.add_argument("--no-hasy", action="store_true")
    ap.add_argument("--no-mnist", action="store_true")
    ap.add_argument("--out", type=str, default=MODEL_PATH)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--report-dir", default=None,
                    help="dossier des graphiques (pour isoler un essai)")
    args = ap.parse_args()
    train(epochs=args.epochs, per_class=args.per_class,
          batch_size=args.batch_size, lr=args.lr, seed=args.seed,
          extra_dir=args.extra, use_hasy=not args.no_hasy,
          use_mnist=not args.no_mnist, out_path=args.out,
          threads=args.threads, report_dir=args.report_dir)


if __name__ == "__main__":
    main()
