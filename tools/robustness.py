"""Mesure la degradation du pipeline quand les conditions se degradent.

On fait varier flou, bruit et perspective sur des scenes de synthese, et on
mesure l'exactitude de reconnaissance a travers tout le pipeline.
Objectif : savoir a partir de quand le systeme lache, plutot que de se
contenter d'un seul chiffre obtenu dans de bonnes conditions.

    python tools/robustness.py --scenes 25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from magicpaper.boxes import find_boxes, sort_boxes_grid
from magicpaper.classify import Classifier
from magicpaper.config import CLASS_TO_IDX, MODEL_PATH, REPORTS_DIR
from magicpaper.sheet import detect_sheet, homography_from_corners, warp_sheet
from magicpaper.synth import DEFAULT_LAYOUT, compose_scene, make_sheet


def one_condition(clf: Classifier, n_scenes: int, seed0: int,
                  blur: float, noise: float, tilt: float) -> Dict:
    bons = total = 0
    grilles = 0
    feuilles = 0
    for k in range(n_scenes):
        rng = np.random.default_rng(seed0 + k)
        sheet, boxes, labels = make_sheet(DEFAULT_LAYOUT, rng=rng)
        from magicpaper.synth import random_corners
        coins = random_corners(1280, 720, rng, strength=tilt)
        sc = compose_scene(sheet, boxes, labels, 1280, 720, rng=rng,
                           corners=coins, noise=noise, blur=blur)
        trouve = detect_sheet(sc.frame)
        if trouve is None:
            continue
        feuilles += 1
        warped = warp_sheet(sc.frame, homography_from_corners(trouve))
        cases = sort_boxes_grid(find_boxes(warped))
        if len(cases) != len(sc.boxes):
            continue
        grilles += 1
        verite = np.array([b.center for b in sc.boxes])
        for case, (sym, _) in zip(cases, clf.classify_boxes(warped, cases)):
            i = int(np.linalg.norm(verite - np.array(case.center),
                                   axis=1).argmin())
            total += 1
            bons += (CLASS_TO_IDX.get(sym, -1) == CLASS_TO_IDX[sc.labels[i]])
    return {"flou": blur, "bruit": noise, "perspective": tilt,
            "feuilles_trouvees": feuilles, "grilles_completes": grilles,
            "scenes": n_scenes, "symboles": total,
            "exactitude": round(bons / total, 4) if total else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenes", type=int, default=25)
    ap.add_argument("--model", default=MODEL_PATH)
    args = ap.parse_args()
    clf = Classifier(args.model)

    conditions: List[Dict] = []
    print("flou (ecart-type gaussien, px) :")
    for blur in (0.0, 0.8, 1.5, 2.5, 4.0, 6.0):
        r = one_condition(clf, args.scenes, 3000, blur, 4.0, 1.0)
        conditions.append({"axe": "flou", **r})
        print(f"   flou={blur:4.1f}  feuille {r['feuilles_trouvees']}/{args.scenes}"
              f"  grille {r['grilles_completes']}/{args.scenes}"
              f"  exactitude {('%.1f %%' % (100*r['exactitude'])) if r['exactitude'] is not None else '-'}")

    print("bruit (ecart-type, niveaux de gris) :")
    for noise in (0.0, 5.0, 12.0, 20.0, 30.0, 45.0):
        r = one_condition(clf, args.scenes, 4000, 0.8, noise, 1.0)
        conditions.append({"axe": "bruit", **r})
        print(f"   bruit={noise:4.1f}  feuille {r['feuilles_trouvees']}/{args.scenes}"
              f"  grille {r['grilles_completes']}/{args.scenes}"
              f"  exactitude {('%.1f %%' % (100*r['exactitude'])) if r['exactitude'] is not None else '-'}")

    print("perspective (1 = nominal) :")
    for tilt in (0.5, 1.0, 2.0, 3.0, 4.0):
        r = one_condition(clf, args.scenes, 5000, 0.8, 4.0, tilt)
        conditions.append({"axe": "perspective", **r})
        print(f"   inclinaison={tilt:4.1f}  feuille {r['feuilles_trouvees']}/{args.scenes}"
              f"  grille {r['grilles_completes']}/{args.scenes}"
              f"  exactitude {('%.1f %%' % (100*r['exactitude'])) if r['exactitude'] is not None else '-'}")

    out = os.path.join(REPORTS_DIR, "robustness.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(conditions, fh, indent=2, ensure_ascii=False)
    print("ecrit :", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
