"""Telecharge tout ce que le depot ne contient pas : MNIST, HASYv2, MediaPipe.

Ces trois jeux pesent plusieurs centaines de Mo, donc ils ne sont pas
versionnes. L'entrainement les telecharge deja tout seul ; ce script sert a
le faire a l'avance, et a voir clairement ce qui manque.

    python tools/download_data.py
    python tools/download_data.py --check
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from magicpaper.config import DATA_DIR, HAND_TASK_PATH


def _mo(path: str) -> str:
    if os.path.isfile(path):
        return f"{os.path.getsize(path) / 1e6:.1f} Mo"
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return f"{total / 1e6:.1f} Mo"


def etat() -> list:
    from magicpaper.datasets import HASY_DIR

    mnist_dir = os.path.join(DATA_DIR, "torchvision", "MNIST")
    return [
        ("MNIST (chiffres 0-9)", mnist_dir, os.path.isdir(mnist_dir)),
        ("HASYv2 (symboles)", HASY_DIR,
         os.path.exists(os.path.join(HASY_DIR, "hasy-data-labels.csv"))),
        ("MediaPipe hand_landmarker", HAND_TASK_PATH,
         os.path.exists(HAND_TASK_PATH)),
    ]


def montrer() -> bool:
    tout = True
    for nom, chemin, present in etat():
        if present:
            print(f"  present   {nom:30s} {_mo(chemin):>10s}  {chemin}")
        else:
            print(f"  MANQUANT  {nom:30s} {'':>10s}  {chemin}")
            tout = False
    return tout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="ne rien telecharger, juste dire ce qui manque")
    ap.add_argument("--skip-mediapipe", action="store_true")
    args = ap.parse_args(argv)

    if args.check:
        print("Etat des donnees :")
        return 0 if montrer() else 1

    ok = True

    print("[1/3] MNIST ...")
    try:
        from magicpaper.datasets import load_mnist
        load_mnist(train=True, limit_per_class=1)
        print("      ok")
    except Exception as exc:                       # pas de reseau, torchvision absent
        print(f"      echec : {exc}")
        ok = False

    print("[2/3] HASYv2 ...")
    try:
        from magicpaper.datasets import download_hasy
        if download_hasy():
            print("      ok")
        else:
            # pas bloquant : l'entrainement remplace les symboles par du synthetique
            print("      indisponible (les symboles seront synthetiques)")
    except Exception as exc:
        print(f"      echec : {exc}")
        ok = False

    if args.skip_mediapipe:
        print("[3/3] MediaPipe ignore")
    else:
        print("[3/3] MediaPipe hand_landmarker ...")
        try:
            from magicpaper.hands import download_model
            print("      ok" if download_model() else "      echec")
            ok = ok and os.path.exists(HAND_TASK_PATH)
        except Exception as exc:
            print(f"      echec : {exc}")
            ok = False

    print("\nEtat des donnees :")
    montrer()
    return 0 if ok else 1


if __name__ == "__main__":                         # pragma: no cover
    raise SystemExit(main())
