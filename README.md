# Magic Paper

Une calculatrice dessinee au feutre sur une feuille blanche. Une camera la
regarde d'en haut, l'application reconnait les touches, et on tape avec le
doigt.

![La calculatrice reconnue et le calcul 12+7 = 19](reports/ui_resultat.png)

Projet de vision par ordinateur : Windows, processeur uniquement (pas de
carte graphique necessaire).

---

## 1. Installation

### Le plus simple

**Double-cliquez sur `run.bat`.**

Il fait tout, dans l'ordre, et ne refait que ce qui manque :

1. cherche Python 3.12 (ou 3.11 / 3.13 / 3.10) ;
2. cree l'environnement virtuel `.venv` ;
3. installe PyTorch (version processeur), OpenCV, MediaPipe, matplotlib... ;
4. entraine le modele s'il n'existe pas (~8 min, une seule fois : il
   telecharge MNIST et HASYv2 au passage) ;
5. demarre l'application sur la camera 0.

La premiere fois prend une quinzaine de minutes (telechargements compris).
Les fois suivantes, le demarrage est immediat.

### A la main

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m magicpaper.train
.venv\Scripts\python.exe -m magicpaper.app --source 0
```

### Si quelque chose ne marche pas

| Probleme | Solution |
|---|---|
| "Python introuvable" | Installez Python 3.12 en cochant *Add Python to PATH* |
| Camera non trouvee | `run.bat 1` (ou 2...) pour essayer une autre camera |
| Pas de camera du tout | `run_demo.bat` : rejoue une video de synthese |
| Feuille mal detectee | Touche `m`, puis cliquez les 4 coins |
| Touche mal reconnue | Clic gauche dessus, puis tapez le bon symbole |

---

## 2. Dessiner la feuille

Sur une feuille blanche A4, au feutre noir, tracez 16 cases et ecrivez un
symbole par case :

```
+-----+-----+-----+-----+
|  7  |  8  |  9  |  ÷  |
+-----+-----+-----+-----+
|  4  |  5  |  6  |  ×  |
+-----+-----+-----+-----+
|  1  |  2  |  3  |  -  |
+-----+-----+-----+-----+
|  C  |  0  |  =  |  +  |
+-----+-----+-----+-----+
```

Conseils qui changent vraiment le resultat :

- **cases fermees**, avec un petit espace entre elles (sinon deux cases
  voisines fusionnent) ;
- **toutes les cases de taille comparable** ;
- symbole **bien au centre**, sans toucher le cadre ;
- feuille **a plat**, entierement dans le champ, les 4 coins visibles ;
- eclairage sans reflet brillant sur le papier.

La disposition exacte n'a pas d'importance pour l'application : elle lit ce
qui est ecrit. Mais l'outil de capture d'ecriture (`retrain.bat`) attend
cette disposition-la, parce qu'il s'en sert comme etiquettes.

---

## 3. Utilisation

```bat
run.bat                    REM camera 0
run.bat 1                  REM camera 1
run.bat --mouse            REM mode souris, sans suivi de main
run.bat --piano            REM demarrer en mode piano
run_demo.bat               REM video de synthese, sans camera
```

En ligne de commande :

```bat
.venv\Scripts\python.exe -m magicpaper.app --source 0
.venv\Scripts\python.exe -m magicpaper.app --source data\videos\demo_12plus7.avi --loop
.venv\Scripts\python.exe -m magicpaper.app --mouse --no-sound --dwell 0.8
```

### Ce qui se passe a l'ecran

1. **RECHERCHE** : l'application cherche la feuille (cadre orange).
2. **STABILISATION x %** : elle lit les cases. Retirez vos mains du champ.
3. **VERROUILLE** : la grille est figee, les touches passent au vert.
4. Posez le doigt sur une touche. **Un anneau se remplit** en 0,5 s, un
   petit son confirme l'appui.
5. **Quittez la touche** avant d'appuyer a nouveau (meme pour la meme
   touche deux fois de suite).
6. Le calcul et le resultat s'affichent en haut.

### Raccourcis

| Touche | Effet |
|---|---|
| `q` / `Echap` | quitter |
| `r` | oublier la grille et re-verrouiller |
| `c` | effacer le calcul |
| `m` | mode manuel : cliquer les 4 coins de la feuille |
| `a` | revenir a la detection automatique des coins |
| `s` | capture d'ecran dans `reports/` |
| `h` | afficher / masquer l'aide |
| `p` | basculer piano / calculatrice |
| clic gauche | selectionner une touche, puis taper `0`-`9` `+` `-` `x` `/` `=` `C` |
| clic droit | symbole suivant sur cette touche |

---

## 4. Les outils

### Reentrainer avec votre ecriture

```bat
retrain.bat
```

Dessinez une feuille avec la disposition ci-dessus, montrez-la a la camera,
appuyez sur **ESPACE** : les 16 symboles sont enregistres d'un coup, deja
etiquetes. Recommencez avec plusieurs feuilles, plusieurs angles et
plusieurs eclairages (10 a 20 captures suffisent), puis `q` : le
reentrainement part tout seul.

```bat
REM equivalent en ligne de commande
.venv\Scripts\python.exe tools\capture_handwriting.py --train
.venv\Scripts\python.exe tools\capture_handwriting.py --train-only
.venv\Scripts\python.exe -m magicpaper.train --extra data\handwriting
```

### Mesurer la qualite en direct (50 appuis guides)

```bat
.venv\Scripts\python.exe tools\live_eval.py --trials 50
.venv\Scripts\python.exe tools\live_eval.py --mouse        REM sans main
.venv\Scripts\python.exe tools\live_eval.py --simulate     REM sans camera
```

L'outil demande une touche au hasard, attend l'appui, et compte les appuis
justes, les faux et le delai. Resultats dans `reports/live_eval.json` et
`reports/live_eval.png`.

### Les tests

```bat
tests.bat
REM ou
.venv\Scripts\python.exe -m pytest tests -v
```

269 tests, dont un test complet qui calcule `12 + 7 = 19` sur une video de
synthese, sans camera.

### Autres

```bat
.venv\Scripts\python.exe tools\reproduce_all.py              REM TOUTES les mesures du rapport
.venv\Scripts\python.exe tools\make_demo.py                  REM images + videos de demo
.venv\Scripts\python.exe tools\eval_pipeline.py --holdout    REM exactitude du pipeline
.venv\Scripts\python.exe tools\robustness.py                 REM flou / bruit / perspective
.venv\Scripts\python.exe -m magicpaper.train --epochs 20     REM reentrainer
```

> `reproduce_all.py` regenere **tous** les chiffres et graphiques de
> `RAPPORT.md` en une commande (sauf ceux qui demandent une vraie camera).

---

## 5. Structure du projet

```
computer_vision_project/
│
├─ run.bat                 demarrage (installe ce qui manque)
├─ run_demo.bat            demonstration sans camera
├─ retrain.bat             capture de votre ecriture + reentrainement
├─ tests.bat               lance les tests
├─ requirements.txt
│
├─ magicpaper/             le code
│   ├─ config.py           constantes (classes, tailles, seuils)
│   ├─ capture.py          camera ou fichier video
│   ├─ sheet.py            coins de la feuille, homographie, 4 clics
│   ├─ boxes.py            cases dessinees, decoupe et normalisation
│   ├─ strokes.py          generateur de glyphes manuscrits
│   ├─ datasets.py         MNIST + HASYv2 + synthetique, augmentation
│   ├─ model.py            le CNN (16 classes)
│   ├─ train.py            entrainement + graphiques
│   ├─ classify.py         inference
│   ├─ layout.py           vote et verrouillage de la grille
│   ├─ hands.py            MediaPipe Tasks, suivi de l'index
│   ├─ pointer.py          doigt / souris / script (interchangeables)
│   ├─ press.py            appui par maintien (0,5 s)
│   ├─ calculator.py       evaluation SANS eval()
│   ├─ sound.py            sons synthetises (winsound)
│   ├─ piano.py            mode piano
│   ├─ engine.py           le pipeline, sans interface
│   ├─ headless.py         execution sans fenetre (tests, mesures)
│   ├─ ui.py               surcouche graphique
│   ├─ app.py              la fenetre
│   └─ synth.py            feuilles et videos de synthese
│
├─ tools/
│   ├─ capture_handwriting.py   capture + reentrainement
│   ├─ live_eval.py             50 appuis guides
│   ├─ eval_pipeline.py         exactitude du pipeline complet
│   ├─ robustness.py            degradation (flou, bruit, perspective)
│   ├─ reproduce_all.py         regenere toutes les mesures du rapport
│   └─ make_demo.py             images et videos de demonstration
│
├─ tests/                  269 tests automatiques
├─ models/cnn16.pt         le modele entraine
├─ data/                   MNIST, HASYv2, videos, votre ecriture
├─ reports/                graphiques, mesures, captures
│
├─ README.md               ce fichier
├─ RAPPORT.md              le rapport (theorie, mesures, limites)
├─ QUESTIONS.md            20 questions / reponses
├─ TEST_ME.md             a faire avec la vraie camera
└─ DECISIONS.md            journal des choix techniques
```

---

## 6. Resultats mesures

| Mesure | Valeur |
|---|---|
| Exactitude du CNN (validation) | **99,40 %** |
| Exactitude du pipeline complet (images de validation) | **99,17 %** |
| Feuille trouvee (60 scenes de synthese) | 60 / 60 |
| 16 cases trouvees sur 16 | 60 / 60 |
| Erreur sur les coins de la feuille | 2,8 px en moyenne (pire : 7,6) |
| 50 appuis guides simules | 50 justes, 0 faux, delai moyen 1,83 s |
| Vitesse, grille verrouillee | 1,2 ms par image |
| Suivi de main MediaPipe | 12,1 ms par image |
| Tests | 269 / 269 |

**Ce qui lache en premier** (mesure par `tools/robustness.py`) : la **mise au
point**. Jusqu'a un flou d'ecart-type 1,5 px tout va bien ; a 2,5 px on ne
trouve plus que 6 grilles sur 25 ; a 4 px, plus aucune. Le **bruit** degrade
en douceur (100 % jusqu'a σ = 12, 81 % a σ = 30) et l'**angle** de la camera
n'a presque aucun effet. Donc : soignez la mise au point, ajoutez de la
lumiere si besoin, et ne vous souciez pas de l'angle.

Details et limites : voir `RAPPORT.md`.
**Ces chiffres sont mesures sur des images de synthese.** La mesure avec
votre vraie camera reste a faire : voir `TEST_ME.md`.
