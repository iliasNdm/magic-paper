# Magic Paper

Réalisé par **NADMI Ilias**

Dépôt : https://github.com/iliasNdm/magic-paper

Une calculatrice dessinée au feutre sur une feuille blanche. Une caméra la
filme d'en haut, le programme reconnaît les touches, et on tape avec le doigt.

![La calculatrice reconnue et le calcul 12+7 = 19](reports/ui_resultat.png)

Projet de vision par ordinateur. Windows, processeur uniquement : aucune carte
graphique n'est nécessaire.

---

## 1. Le problème et l'idée

Un objet dessiné à la main n'a aucune des propriétés sur lesquelles on
s'appuie d'habitude. Pas de marqueur, pas de code, pas de dimensions connues,
pas de couleur de repère. Les traits sont irréguliers, la feuille est vue de
biais, la main qui tape projette une ombre et cache une partie du dessin.

L'idée du projet est de ne rien imposer à l'utilisateur. Il dessine 16 cases
avec un symbole dedans, pose la feuille sous la caméra, et le programme
découvre tout seul où est la feuille, où sont les cases, et ce qui est écrit
dans chacune. Rien n'est codé en dur : si on déplace le `7` et le `3`, la
calculatrice le suit.

Ce que fait l'application une fois lancée :

- elle trouve la feuille dans l'image et la redresse comme si on la
  photographiait de face ;
- elle repère les 16 cases dessinées et lit le symbole de chacune ;
- elle fige la grille quand elle est sûre d'elle ;
- elle suit le bout de l'index et déclenche un appui quand le doigt reste
  immobile sur une touche ;
- elle affiche le calcul, puis le résultat ;
- en mode piano, les mêmes touches jouent des notes.

---

## 2. Comment ça marche

Le traitement est une chaîne de neuf étapes. Chacune repose sur une notion de
vision par ordinateur.

**1. Trouver la feuille.** L'image est convertie en niveaux de gris, puis
binarisée par la méthode d'Otsu, qui choisit elle-même le seuil en séparant au
mieux les deux groupes de pixels de l'image. On extrait les contours, on les
simplifie avec Douglas-Peucker, et on garde le plus grand quadrilatère
convexe. Notions : seuillage automatique, contours, approximation polygonale.

**2. Redresser.** Les quatre coins trouvés et les quatre coins d'un
rectangle au format A4 donnent une **homographie** : la transformation à huit
degrés de liberté qui relie deux vues planes d'un même plan. Quatre
correspondances de points suffisent à la calculer. On obtient une image de la
feuille vue de face, toujours à la même taille, quelle que soit l'inclinaison
de la caméra. Notions : homographie, transformation perspective.

**3. Trouver les cases.** Sur l'image redressée, un **seuillage adaptatif
gaussien** remplace Otsu : le seuil est calculé localement, donc une ombre sur
un côté de la feuille ne noie plus les traits. Les contours sont extraits avec
la hiérarchie complète. Une case dessinée se reconnaît à sa structure : c'est
un contour fermé qui **contient un autre contour**, le symbole. Notions :
seuillage local, hiérarchie des contours.

**4. Découper un symbole.** Chaque case est rognée vers l'intérieur pour
enlever le trait du cadre. On cherche la boîte englobante de l'encre, on la
met à l'échelle en gardant les proportions, puis on la centre sur son **centre
de masse** calculé avec les moments de l'image. C'est exactement le
prétraitement de MNIST, et c'est ce qui permet à un réseau entraîné sur MNIST
de lire un chiffre écrit au feutre. Notions : moments d'image, normalisation.

**5. Classer.** Un petit réseau de neurones convolutif, deux blocs
convolution + pooling, 468 976 paramètres, 16 sorties : les dix chiffres et
`+ - x / = C`. Il tourne sur processeur. Notions : CNN, classification.

**6. Voter et verrouiller.** Une seule image ne suffit pas. Le programme
accumule les prédictions sur plusieurs images successives et chaque case garde
le symbole dont la somme des confiances est la plus forte. Quand la grille est
stable, elle est **figée** : plus aucune redétection, ce qui rend le reste du
programme insensible à la main qui passe au-dessus. Notions : vote temporel,
suivi.

**7. Suivre le doigt.** MediaPipe HandLandmarker renvoie 21 points par main ;
le point 8 est le bout de l'index. La position est lissée exponentiellement,
avec remise à zéro du lissage en cas de saut, pour éviter que le pointeur
traîne derrière le doigt. Notions : détection de points clés, filtrage
temporel.

**8. Appuyer.** Une caméra unique ne voit pas la profondeur : elle ne peut pas
savoir si le doigt touche le papier ou flotte deux centimètres au-dessus. Le
programme ne détecte donc pas un contact, il détecte une **immobilité** : le
doigt doit rester dans la même touche pendant 0,5 s. Il faut ensuite quitter la
touche avant de pouvoir appuyer à nouveau, même sur la même touche. Notions :
machine à états, limite de la vision monoculaire.

**9. Calculer.** L'expression est découpée en jetons, convertie en notation
polonaise inverse par l'algorithme shunting-yard, puis évaluée sur une pile.
La fonction `eval()` de Python n'est jamais utilisée : une touche mal reconnue
ne doit pas pouvoir exécuter du code.

Le détail de chaque étape, avec les formules et les choix de seuils, est dans
[RAPPORT.md](RAPPORT.md).

---

## 3. Installation sous Windows

### Le plus simple

Double-cliquez sur **`run.bat`**. Il fait tout dans l'ordre et ne refait que
ce qui manque :

1. cherche Python 3.12 (ou 3.11 / 3.13 / 3.10) ;
2. crée l'environnement virtuel `.venv` ;
3. installe PyTorch version processeur, OpenCV, MediaPipe, matplotlib ;
4. entraîne le modèle s'il manque, en téléchargeant MNIST et HASYv2 au
   passage ;
5. démarre l'application sur la caméra 0.

Le modèle entraîné est déjà dans le dépôt (`models/cnn16.pt`, 1,8 Mo), donc
l'étape 4 est normalement sautée. La première installation prend quelques
minutes, le temps des téléchargements.

### À la main

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe tools\download_data.py
.venv\Scripts\python.exe -m magicpaper.app --source 0
```

### Télécharger les jeux de données

Les jeux de données et le modèle de main ne sont pas dans le dépôt : ils
pèsent environ 260 Mo. Un script les récupère :

```bat
.venv\Scripts\python.exe tools\download_data.py
.venv\Scripts\python.exe tools\download_data.py --check    REM dire ce qui manque, sans rien télécharger
```

Il télécharge trois choses, et dit où elles vont :

| Quoi | Où | Taille |
|---|---|---|
| MNIST, via torchvision | `data/torchvision/` | 66 Mo |
| HASYv2, depuis Zenodo | `data/hasy/` | 184 Mo |
| MediaPipe `hand_landmarker.task` | `assets/` | 7,8 Mo |

Le programme télécharge ces fichiers tout seul au moment où il en a besoin :
MNIST et HASYv2 au premier entraînement, le modèle MediaPipe au premier suivi
de main. Le script sert à le faire à l'avance, par exemple avant une
démonstration sans réseau. Si HASYv2 est indisponible, l'entraînement continue
quand même : les symboles manquants sont remplacés par des glyphes
synthétiques.

### Si quelque chose ne marche pas

| Problème | Solution |
|---|---|
| « Python introuvable » | Installez Python 3.12 en cochant *Add Python to PATH* |
| Caméra non trouvée | `run.bat 1` (ou 2...) pour essayer une autre caméra |
| Pas de caméra du tout | `run_demo.bat` : rejoue une vidéo de synthèse |
| Feuille mal détectée | Touche `m`, puis cliquez les 4 coins |
| Touche mal reconnue | Clic gauche dessus, puis tapez le bon symbole |

---

## 4. Utilisation

### Dessiner la feuille

Sur une feuille blanche A4, au feutre noir, tracez 16 cases et écrivez un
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

Ce qui change vraiment le résultat :

- cases **fermées**, avec un petit espace entre elles, sinon deux cases
  voisines fusionnent ;
- cases de **taille comparable** ;
- symbole **bien au centre**, sans toucher le cadre ;
- feuille **à plat**, entièrement dans le champ, les 4 coins visibles ;
- pas de reflet brillant sur le papier, et une image **nette** : c'est la mise
  au point qui lâche en premier, voir les résultats plus bas.

La disposition exacte n'a pas d'importance pour l'application, qui lit ce qui
est écrit. Seul l'outil de capture d'écriture (`retrain.bat`) attend cette
disposition-là, parce qu'il s'en sert comme étiquettes.

### Lancer

```bat
run.bat                    REM caméra 0
run.bat 1                  REM caméra 1
run.bat --mouse            REM mode souris, sans suivi de main
run.bat --piano            REM démarrer en mode piano
run_demo.bat               REM vidéo de synthèse, sans caméra
tests.bat                  REM lancer les tests
```

### Ce qui se passe à l'écran

1. **RECHERCHE** : le programme cherche la feuille, cadre orange.
2. **STABILISATION x %** : il lit les cases. Retirez vos mains du champ.
3. **VERROUILLÉ** : la grille est figée, les touches passent au vert.
4. Posez le doigt sur une touche. Un anneau se remplit en 0,5 s, un son
   confirme l'appui.
5. Quittez la touche avant d'appuyer à nouveau, même pour appuyer deux fois
   de suite au même endroit.
6. Le calcul puis le résultat s'affichent en haut.

### Raccourcis

| Touche | Effet |
|---|---|
| `q` / `Échap` | quitter |
| `r` | oublier la grille et re-verrouiller |
| `c` | effacer le calcul |
| `m` | mode manuel : cliquer les 4 coins de la feuille |
| `a` | revenir à la détection automatique des coins |
| `s` | capture d'écran dans `reports/` |
| `h` | afficher ou masquer l'aide |
| `p` | basculer piano / calculatrice |
| clic gauche | sélectionner une touche, puis taper `0`-`9` `+` `-` `x` `/` `=` `C` |
| clic droit | symbole suivant sur cette touche |

### Les outils

```bat
.venv\Scripts\python.exe tools\download_data.py              REM MNIST, HASYv2, MediaPipe
.venv\Scripts\python.exe tools\reproduce_all.py              REM regénère toutes les mesures du rapport
.venv\Scripts\python.exe tools\eval_pipeline.py --holdout    REM exactitude du pipeline complet
.venv\Scripts\python.exe tools\robustness.py                 REM flou, bruit, perspective
.venv\Scripts\python.exe tools\live_eval.py --trials 50      REM 50 appuis guidés, vraie caméra
.venv\Scripts\python.exe tools\live_eval.py --simulate       REM les mêmes, sans caméra
.venv\Scripts\python.exe tools\make_demo.py                  REM images et vidéos de démonstration
.venv\Scripts\python.exe -m magicpaper.train --epochs 20     REM réentraîner
retrain.bat                                                  REM capturer votre écriture, puis réentraîner
```

`reproduce_all.py` régénère tous les chiffres et graphiques de `RAPPORT.md` en
une commande, sauf ceux qui demandent une vraie caméra.

---

## 5. Résultats mesurés

### 5.1 Tests sur images de synthèse

Toutes les valeurs ci-dessous viennent d'images fabriquées par le programme
lui-même (`magicpaper/synth.py`), qui simule la perspective, l'éclairage
inégal, les ombres, le bruit et le flou. Elles sont reproductibles avec
`tools/reproduce_all.py`.

| Mesure | Valeur | Comment |
|---|---|---|
| Exactitude du CNN, validation | **99,40 %** | 4 163 images de validation |
| Pipeline complet, glyphes de synthèse | **100 %** | 960 symboles, 60 scènes |
| Pipeline complet, glyphes jamais vus à l'entraînement | **99,17 %** | 960 symboles, 60 scènes |
| Feuille trouvée | 60 / 60 scènes | |
| 16 cases trouvées sur 16 | 60 / 60 scènes | |
| Erreur sur les coins de la feuille | 2,82 px en moyenne, 7,61 px au pire | 40 scènes |
| 50 appuis guidés, doigt **simulé** | 50 justes, 0 faux, délai moyen 1,83 s | |
| Tests automatiques | 269 / 269 | dont un test de bout en bout qui calcule `12 + 7 = 19` |

Le chiffre à retenir est **99,17 %**, pas 100 % : c'est celui obtenu sur des
glyphes que le réseau n'a jamais vus. Sans cette précaution, le générateur qui
dessine la feuille de test serait aussi celui qui a fourni les données
d'entraînement, et la mesure se noterait elle-même.

Vitesse, processeur AMD, un seul fil d'exécution :

| Étape | Temps par image |
|---|---|
| Phase de recherche de la grille | 24,8 ms |
| Grille verrouillée | **1,2 ms** |
| Suivi de main MediaPipe | 12,1 ms |

Le verrouillage de la grille est ce qui rend le programme fluide : une fois la
grille figée, il ne reste que le suivi du doigt.

**Ce qui lâche en premier**, mesuré par `tools/robustness.py` sur 25 scènes
par point :

- **mise au point** : tout va bien jusqu'à un flou d'écart-type 1,5 px ; à
  2,5 px on ne trouve plus que 6 grilles complètes sur 25 ; à 4 px, aucune ;
- **bruit** : dégradation douce, 100 % jusqu'à σ = 12, puis 81 % à σ = 30 ;
- **angle de la caméra** : aucun effet mesurable jusqu'à 4 fois l'inclinaison
  nominale.

Conclusion contre-intuitive : pour ce système, la netteté compte beaucoup plus
que l'angle de vue.

### 5.2 Tests avec une vraie caméra

**Aucune mesure n'a été faite avec une vraie caméra et une vraie feuille.**

Le code du suivi de main et de la caméra fonctionne, et l'application démarre,
mais aucun chiffre d'exactitude n'a été relevé dans ces conditions. Les
mesures de la section 5.1 ne remplacent pas cette mesure-là : les images de
synthèse n'imitent pas les reflets du papier, le flou de bougé, la balance des
blancs, la compression de la webcam ni le feutre qui bave. **L'exactitude
réelle sera inférieure à 99,17 %.**

La commande qui donnera le vrai chiffre est :

```bat
.venv\Scripts\python.exe tools\live_eval.py --trials 50
```

Elle demande une touche au hasard, attend l'appui, et compte les appuis
justes, les faux et le délai. Les résultats sont écrits dans
`reports/live_eval.json` et `reports/live_eval.png`.

De même, le suivi de main n'est pas couvert par les tests automatiques, faute
de vraie main : MediaPipe ne reconnaît pas la main dessinée dans les images de
synthèse. C'est une absence vérifiée, pas une supposition.

---

## 6. Limites

1. **Le maintien n'est pas un contact.** Une caméra unique ne voit pas la
   profondeur. Un doigt qui survole une touche sans la toucher déclenche
   quand même l'appui. C'est la limite de fond du projet.
2. **Tous les chiffres publiés viennent d'images de synthèse.** Voir la
   section 5.2.
3. **Le suivi de main n'est pas testé automatiquement.**
4. **Les touches doivent avoir des tailles comparables** : le filtre accepte
   de 0,40 à 1,85 fois l'aire médiane, donc une touche deux fois plus large
   qu'une autre est rejetée.
5. **Les cases doivent être séparées.** Deux cadres qui se touchent
   fusionnent ; le filtre anti-fusion rattrape la plupart des cas, pas tous.
6. **La feuille doit être entièrement visible**, à plat, les 4 coins dans le
   champ. Sinon il faut passer par les 4 clics manuels.
7. **Une seule main suivie**, et seulement le bout de l'index.
8. **16 classes seulement** : ni parenthèses, ni virgule, ni nombre négatif
   saisi directement.
9. **Pas de détection de changement de feuille** : si vous changez de feuille
   sans appuyer sur `r`, l'ancienne grille reste verrouillée.
10. **Le son est limité à Windows** (`winsound`). Ailleurs, tout fonctionne
    sans son.

---

## 7. Structure du projet

```
magic-paper/
│
├─ run.bat                 démarrage, installe ce qui manque
├─ run_demo.bat            démonstration sans caméra
├─ retrain.bat             capture de votre écriture, puis réentraînement
├─ tests.bat               lance les tests
├─ requirements.txt
│
├─ magicpaper/             le code
│   ├─ config.py           constantes : classes, tailles, seuils
│   ├─ capture.py          caméra ou fichier vidéo
│   ├─ sheet.py            coins de la feuille, homographie, 4 clics
│   ├─ boxes.py            cases dessinées, découpe et normalisation
│   ├─ strokes.py          générateur de glyphes manuscrits
│   ├─ datasets.py         MNIST + HASYv2 + synthétique, augmentation
│   ├─ model.py            le CNN, 16 classes
│   ├─ train.py            entraînement et graphiques
│   ├─ classify.py         inférence
│   ├─ layout.py           vote et verrouillage de la grille
│   ├─ hands.py            MediaPipe Tasks, suivi de l'index
│   ├─ pointer.py          doigt, souris ou script, interchangeables
│   ├─ press.py            appui par maintien
│   ├─ calculator.py       évaluation sans eval()
│   ├─ sound.py            sons synthétisés
│   ├─ piano.py            mode piano
│   ├─ engine.py           le pipeline, sans interface
│   ├─ headless.py         exécution sans fenêtre, pour les tests
│   ├─ ui.py               surcouche graphique
│   ├─ app.py              la fenêtre
│   └─ synth.py            feuilles et vidéos de synthèse
│
├─ tools/
│   ├─ download_data.py         MNIST, HASYv2, modèle MediaPipe
│   ├─ capture_handwriting.py   capture et réentraînement
│   ├─ live_eval.py             50 appuis guidés
│   ├─ eval_pipeline.py         exactitude du pipeline complet
│   ├─ robustness.py            flou, bruit, perspective
│   ├─ reproduce_all.py         regénère toutes les mesures du rapport
│   └─ make_demo.py             images et vidéos de démonstration
│
├─ tests/                  269 tests automatiques
├─ models/cnn16.pt         le modèle entraîné, 1,8 Mo
├─ reports/                graphiques et mesures
│
├─ README.md               ce fichier
├─ RAPPORT.md              le rapport : théorie, mesures, limites
└─ DECISIONS.md            journal des choix techniques
```

Les dossiers `data/torchvision/`, `data/hasy/` et le fichier
`assets/hand_landmarker.task` sont créés par `tools/download_data.py` et ne
sont pas versionnés.

---

## 8. Sources des données et des modèles

| Source | Ce qu'elle apporte | D'où elle vient |
|---|---|---|
| MNIST | les dix chiffres manuscrits | `torchvision.datasets.MNIST`, téléchargé automatiquement |
| HASYv2 | les symboles `+`, `-`, `x`, `/`, `C` | [archive Zenodo, enregistrement 259444](https://zenodo.org/record/259444), jeu de Martin Thoma ([arXiv:1701.08380](https://arxiv.org/abs/1701.08380)) |
| Générateur interne | tous les symboles, et la totalité du `=` | `magicpaper/strokes.py`, écrit pour ce projet |
| MediaPipe HandLandmarker, modèle float16 | suivi du bout de l'index | [modèle publié par Google](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) |
| PyTorch, OpenCV, NumPy, matplotlib | réseau de neurones, traitement d'image, graphiques | voir `requirements.txt` |

Les licences de chaque source sont celles de leurs pages d'origine ; ce dépôt
ne redistribue ni MNIST ni HASYv2, il les télécharge.

HASYv2 ne contient **aucun** signe `=`. Cette classe est donc entièrement
produite par le générateur interne, ce qui explique qu'elle soit la mieux
reconnue des seize : elle est la plus régulière, et c'est précisément pour
cela que son score n'est pas un bon indicateur.

Le modèle `models/cnn16.pt` a été entraîné pour ce projet, sur 22 400 images
d'entraînement et 4 163 images de validation.
