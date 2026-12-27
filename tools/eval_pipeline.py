"""Mesure l'exactitude de reconnaissance sur le pipeline complet.

On part d'images de camera, on redresse, on detecte les cases, on decoupe et
on classe. Aucune imagette n'est prise directement dans le jeu de donnees :
c'est ce qui rend le chiffre comparable a un usage reel.

    python tools/eval_pipeline.py --scenes 60
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from magicpaper.boxes import find_boxes, sort_boxes_grid
from magicpaper.charts import confusion_matrix, plot_confusion
from magicpaper.classify import Classifier
from magicpaper.config import CLASS_TO_IDX, CLASSES, MODEL_PATH, REPORTS_DIR
from magicpaper.sheet import detect_sheet, homography_from_corners, warp_sheet
from magicpaper.datasets import load_npz
from magicpaper.synth import make_scene, make_scene_from_bitmaps


def holdout_pool(path: str = os.path.join("data", "dataset.npz")) -> dict:
    """Images de validation, par classe : jamais vues a l'entrainement.

    Sans ca, le generateur qui dessine la feuille de test est aussi celui qui a
    fourni les donnees d'entrainement, et la mesure se note elle-meme.
    """
    bundle = load_npz(path)
    pool = {c: [] for c in CLASSES}
    for img, lab in zip(bundle.val_x, bundle.val_y):
        pool[CLASSES[int(lab)]].append(img)
    return pool


def evaluate(n_scenes: int = 60, model_path: str = MODEL_PATH,
             seed0: int = 1000, verbose: bool = True,
             holdout: bool = False,
             out_name: str = "") -> dict:
    clf = Classifier(model_path)
    pool = holdout_pool() if holdout else None
    y_true, y_pred, confs = [], [], []
    scenes_ok = 0
    boxes_found = []
    t0 = time.time()

    for k in range(n_scenes):
        sc = (make_scene_from_bitmaps(pool, seed=seed0 + k) if holdout
              else make_scene(seed=seed0 + k))
        coins = detect_sheet(sc.frame)
        if coins is None:
            boxes_found.append(0)
            continue
        warped = warp_sheet(sc.frame, homography_from_corners(coins))
        cases = sort_boxes_grid(find_boxes(warped))
        boxes_found.append(len(cases))
        if len(cases) != len(sc.boxes):
            continue
        scenes_ok += 1
        # apparie chaque case detectee a la case verite la plus proche
        verite = np.array([b.center for b in sc.boxes])
        preds = clf.classify_boxes(warped, cases)
        for case, (sym, conf) in zip(cases, preds):
            i = int(np.linalg.norm(verite - np.array(case.center),
                                   axis=1).argmin())
            y_true.append(CLASS_TO_IDX[sc.labels[i]])
            y_pred.append(CLASS_TO_IDX.get(sym, -1))
            confs.append(conf)

    dt = time.time() - t0
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = float((y_true == y_pred).mean()) if len(y_true) else 0.0
    cm = confusion_matrix(y_true, y_pred)
    per_class = np.divide(np.diag(cm), np.maximum(cm.sum(axis=1), 1))

    result = {
        "mode": "holdout" if holdout else "glyphes_synthetiques",
        "scenes": n_scenes,
        "scenes_avec_16_cases": scenes_ok,
        "taux_detection_grille": scenes_ok / max(1, n_scenes),
        "symboles_testes": int(len(y_true)),
        "exactitude_pipeline": acc,
        "confiance_moyenne": float(np.mean(confs)) if confs else 0.0,
        "secondes": round(dt, 1),
        "par_classe": {c: round(float(a), 4)
                       for c, a in zip(CLASSES, per_class)},
    }
    if verbose:
        print(f"scenes            : {n_scenes}")
        print(f"grilles completes : {scenes_ok}/{n_scenes} "
              f"({100*result['taux_detection_grille']:.1f} %)")
        print(f"symboles testes   : {len(y_true)}")
        print(f"EXACTITUDE        : {acc*100:.2f} %")
        print(f"confiance moyenne : {result['confiance_moyenne']*100:.1f} %")
        print("par classe :")
        for c, a, n in zip(CLASSES, per_class, cm.sum(axis=1)):
            print(f"   {c!r:5s} {a*100:6.2f} %  ({int(n)})")
        erreurs = [(CLASSES[i], CLASSES[j], int(cm[i, j]))
                   for i in range(len(CLASSES)) for j in range(len(CLASSES))
                   if i != j and cm[i, j] > 0]
        if erreurs:
            print("confusions :", ", ".join(f"{a}->{b} x{n}"
                                            for a, b, n in sorted(
                                                erreurs, key=lambda e: -e[2])))
    os.makedirs(REPORTS_DIR, exist_ok=True)
    suffix = out_name or ("pipeline_holdout" if holdout else "pipeline")
    plot_confusion(cm, os.path.join(REPORTS_DIR, f"confusion_{suffix}.png"),
                   title=("Matrice de confusion - pipeline, images de "
                          "validation (%)" if holdout else
                          "Matrice de confusion - pipeline complet (%)"))
    with open(os.path.join(REPORTS_DIR, f"eval_{suffix}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", type=int, default=60)
    ap.add_argument("--model", default=MODEL_PATH)
    ap.add_argument("--holdout", action="store_true",
                    help="utiliser les images de validation (plus honnete)")
    args = ap.parse_args()
    evaluate(args.scenes, args.model, holdout=args.holdout)
