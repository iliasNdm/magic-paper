# Magic Paper — rapport de projet

**Vision par ordinateur — Windows, processeur uniquement**

---

## 1. Objectif

Transformer une feuille de papier sur laquelle on a dessine une calculatrice
au feutre en une calculatrice reellement utilisable : une camera regarde la
feuille d'en haut, le programme reconnait les touches dessinees, suit le
bout de l'index, et declenche un appui quand le doigt reste immobile sur une
touche.

Trois contraintes ont guide tout le projet :

1. **Processeur uniquement.** Pas de carte graphique : le reseau doit rester
   petit et le traitement par image court.
2. **Developpement sans camera.** Il fallait pouvoir tout developper et tout
   tester sans materiel : c'est le role du generateur d'images de synthese.
3. **Aucun resultat invente.** Tous les chiffres de ce rapport viennent d'une
   mesure reproductible, et chaque mesure dit ce qu'elle ne mesure pas.

![Exemple de feuille vue par la camera](reports/exemple_feuille.png)

---

## 2. Le pipeline, etape par etape

```
  camera / video
        │
        ▼
  [1] detection de la feuille  ──────────► 4 coins
        │                                    │
        ▼                                    ▼
  [2] homographie  ◄───────────── repli : 4 clics de souris
        │
        ▼  feuille "a plat" 800 x 1130
  [3] seuillage adaptatif + contours ─────► 16 cases
        │
        ▼
  [4] decoupe + normalisation 28 x 28 ────► 16 imagettes
        │
        ▼
  [5] CNN 16 classes ─────────────────────► 16 symboles + confiances
        │
        ▼
  [6] vote + verrouillage de la grille
        │
        ▼
  [7] MediaPipe ──► bout de l'index ──► homographie ──► point sur la feuille
        │
        ▼
  [8] appui par maintien (0,5 s)  ────────► symbole
        │
        ▼
  [9] calcul sans eval()  ────────────────► expression + resultat
```

---

### Etape 1 et 2 — Trouver la feuille et la redresser

**La theorie.** Une feuille est un plan. L'image d'un plan par une camera
sténopé est liee au plan lui-meme par une **homographie** : une
transformation projective, representee par une matrice 3 x 3 definie a un
facteur pres, donc **8 degres de liberte**. Un point `(x, y)` du plan devient

```
        ⎡x'⎤   ⎡h11 h12 h13⎤ ⎡x⎤                  x'          y'
        ⎢y'⎥ = ⎢h21 h22 h23⎥ ⎢y⎥   puis   u = ───── ,  v = ─────
        ⎣w'⎦   ⎣h31 h32 h33⎦ ⎣1⎦                  w'          w'
```

Chaque correspondance de points donne 2 equations ; **4 points suffisent**
donc a determiner les 8 inconnues. C'est exactement ce que fait
`cv2.getPerspectiveTransform` a partir des 4 coins de la feuille.

Les droites restent des droites (c'est une transformation projective), mais
ni les longueurs ni les angles ne sont conserves : c'est bien pour cela
qu'une feuille rectangulaire apparait comme un trapeze.

**En pratique.** `sheet.detect_sheet()` cherche le plus grand quadrilatere
clair, avec deux strategies en parallele :

1. **seuillage d'Otsu** sur la luminance. Otsu choisit le seuil qui maximise
   la variance inter-classes entre "sombre" et "clair" — ideal quand la
   feuille claire se detache d'un bureau plus sombre ;
2. **contours de Canny** suivis d'une fermeture morphologique, pour les cas
   ou le contraste global est faible mais les bords nets.

Pour chaque contour candidat, `approxPolyDP` (algorithme de
Ramer–Douglas–Peucker) simplifie le contour jusqu'a obtenir 4 sommets.
Les coins sont ensuite ordonnes (haut-gauche, haut-droit, bas-droit,
bas-gauche) par l'astuce classique : la somme `x + y` est minimale en
haut-gauche et maximale en bas-droit ; la difference separe les deux autres.

**Repli manuel.** Touche `m` : on clique les 4 coins. Indispensable quand la
feuille est posee sur un fond clair ou partiellement hors champ.

**Mesure.** Sur 40 scenes de synthese : feuille trouvee **40 fois sur 40**,
erreur maximale sur un coin **2,82 px en moyenne**, **7,61 px au pire**
(images 1280 x 720).

---

### Etape 3 — Trouver les cases dessinees

**La theorie.** Un seuillage global echoue des qu'il y a une ombre : le
meme seuil ne peut pas convenir a la fois au coin eclaire et au coin
ombre. Le **seuillage adaptatif** calcule un seuil *local* :

```
   pixel = encre   si   I(x,y) < moyenne_gaussienne_du_voisinage(x,y) − C
```

Le voisinage fait ici 35 x 35 pixels et `C = 10`. Comme le seuil suit
l'eclairage, une ombre portee ne cree plus de fausse encre.

Ensuite `findContours` en mode `RETR_TREE` conserve la **hierarchie** des
contours. Une case dessinee est un contour qui **possede au moins un
enfant** : le symbole ecrit a l'interieur. Ce seul critere elimine deja la
plupart des taches.

**Filtres ajoutes apres mesure.** La premiere version trouvait 16 a 18
cases. Deux faux positifs revenaient :

- le **trou interieur d'un `0`** dessine ;
- **deux cases fusionnees** quand les traits traces a main levee se
  touchent.

Deux regles geometriques les eliminent :

1. une case qui **contient deux autres candidats** plus petits est une
   fusion : on la supprime ;
2. on ne garde que les aires comprises entre **0,40 et 1,85 fois la
   mediane** des aires. Les touches d'une calculatrice dessinee ont des
   tailles comparables.

**Mesure.** Apres correction : **16 cases sur 16, pour 60 scenes sur 60.**

---

### Etape 4 — Decouper un symbole en gardant ses proportions

C'est l'etape la plus discrete et la plus importante.

1. on rogne 18 % de chaque cote pour enlever le trait du cadre ;
2. on binarise l'interieur (seuillage adaptatif local) ;
3. on cherche la **boite englobante de l'encre** ;
4. on met a l'echelle pour que le **grand cote** fasse 20 px — donc **a
   proportions constantes** : un `1` reste fin, un `0` reste rond ;
5. on centre dans une image 28 x 28, puis on recale sur le **centre de
   masse** (moments d'ordre 1 : `cx = m10/m00`, `cy = m01/m00`).

C'est exactement le pretraitement historique de MNIST — ce qui n'est pas un
hasard : **le meme code, `normalize_symbol()`, est utilise pour preparer les
donnees d'entrainement et pour traiter ce que voit la camera.** Si les deux
differaient, le reseau verrait a l'usage des images d'une autre distribution
que celles sur lesquelles il a appris, et l'exactitude s'effondrerait quelle
que soit la qualite du reseau.

**Pourquoi ne pas etirer pour remplir le carre ?** Parce que les proportions
*sont* de l'information. Etire pour remplir 28 x 28, un `1` devient un pave
indiscernable d'un `0` deforme.

---

### Etape 5 — Le reseau de neurones

**Architecture** (`magicpaper/model.py`), volontairement petite :

```
entree 1 x 28 x 28
  Conv 3x3, 32  → BatchNorm → ReLU
  Conv 3x3, 32  → BatchNorm → ReLU
  MaxPool 2x2                          → 32 x 14 x 14
  Dropout 0,15
  Conv 3x3, 64  → BatchNorm → ReLU
  Conv 3x3, 64  → BatchNorm → ReLU
  MaxPool 2x2                          → 64 x 7 x 7
  Dropout 0,15
  Flatten (3136) → Linear 128 → ReLU → Dropout 0,3 → Linear 16
```

**468 976 parametres.**

**Pourquoi une convolution ?** Une couche dense sur 784 pixels apprendrait un
poids par pixel : un `5` ecrit 3 px plus a droite serait un motif totalement
different. Une convolution **partage ses poids** sur toute l'image : elle
apprend des detecteurs de traits (bords, coins, boucles) valables partout.
Elle a donc beaucoup moins de parametres et generalise mieux.

**Pourquoi le max-pooling ?** Il ne garde que le maximum local : la reponse
devient insensible a un petit deplacement. Il reduit aussi la resolution,
donc le cout.

**Pourquoi la BatchNorm ?** Elle normalise les activations de chaque couche
sur le lot. L'entrainement est plus rapide et bien moins sensible au choix
du taux d'apprentissage.

**Pourquoi le dropout ?** Il eteint au hasard une partie des neurones a
chaque passe d'entrainement. Le reseau ne peut plus dependre d'un seul
chemin : cela limite le sur-apprentissage.

**Entrainement.** AdamW, `weight_decay = 1e-4`, entropie croisee avec
`label_smoothing = 0,05`, ordonnanceur OneCycle (`max_lr = 1,5e-3`),
15 epoques, lots de 128.

> *Le lissage d'etiquettes explique pourquoi la perte ne descend pas vers 0 :
> la cible n'est pas `1,0` mais `0,95`, donc il reste une perte incompressible
> d'environ 0,35. C'est voulu : le modele devient moins sur de lui, et ses
> confiances deviennent exploitables pour marquer une touche "incertaine".*

---

### Les donnees : le cas du signe `=`

| classe | MNIST | HASYv2 | synthetique | total |
|---|---:|---:|---:|---:|
| `0` … `9` | 1400 | — | 489 | 1889 |
| `×` | — | 1400 (`\times`) | 489 | 1889 |
| `÷` | — | 335 (`\div`) | 1065 | 1400 |
| `C` | — | 201 (`C`, `c`) | 1199 | 1400 |
| `+` | — | 90 | 1310 | 1400 |
| `-` | — | 118 | 1282 | 1400 |
| `=` | — | **0** | **1400** | 1400 |

**HASYv2 ne contient aucun signe `=`.** Les 168 233 images ont ete
telechargees et les etiquettes comptees : aucune ne vaut `=`. (`\equiv`
existe, mais c'est le symbole a trois barres.) `+`, `-` et `C` existent mais
sont trop rares pour entrainer une classe.

**Solution : un generateur de traces** (`magicpaper/strokes.py`). Chaque
symbole est decrit par des traits vectoriels dans le carre unite. A chaque
tirage :

1. les points de controle sont bruites (loi normale) ;
2. ils sont lisses par une interpolation de **Catmull-Rom** (une spline qui
   passe par tous ses points de controle) ;
3. une transformation affine aleatoire ajoute rotation, inclinaison et
   etirement ;
4. le trait est trace avec une **epaisseur variant le long du parcours**,
   comme un feutre tenu a la main.

![Les 16 classes generees, 6 variantes chacune](reports/glyph_preview.png)

**Augmentation** (`datasets.augment`), pensee pour les defauts reels d'une
camera : epaississement / amincissement du trait (feutre fin ou gros
marqueur), rotation (σ = 8°), echelle (0,82–1,12), cisaillement, translation,
flou gaussien, **gradient d'eclairage**, bruit du capteur, et trous
aleatoires dans le trait (feutre qui saute). Chaque image augmentee repasse
par `normalize_symbol()` — comme devant la camera.

Un plancher de **35 % de synthetique est impose meme aux classes bien
fournies** : MNIST et HASYv2 sont ecrits au stylo fin sur tablette, la
camera voit du feutre epais sur du papier.

![Le jeu de donnees final](reports/dataset_preview.png)

---

### Etape 6 — Vote et verrouillage de la grille

Une seule image peut mal lire une case. Tant que la grille n'est pas
verrouillee, chaque image ajoute un **vote** pondere par la confiance du
reseau ; le symbole retenu est celui dont la **somme** des confiances est la
plus grande. Une erreur isolee est donc corrigee par les images suivantes.

La confiance affichee vaut

```
   confiance = (confiance moyenne du gagnant) x (taux d'accord entre images)
```

Une touche sur laquelle le reseau hesite reste donc marquee **en rouge**,
meme apres de nombreux votes : c'est l'indice visuel qui dit ou corriger.

**Verrouillage** quand, pendant **12 images consecutives** :

- le nombre de cases est constant,
- chaque centre a bouge de moins de **12 px**,
- **aucune main n'est visible**.

**Correction manuelle.** Clic gauche sur une touche, puis on tape le bon
symbole ; ou clic droit pour faire defiler les 16 symboles. Une correction
manuelle est definitive : elle ne peut plus etre ecrasee par un vote.

---

### Etape 7 — Suivre le doigt

**MediaPipe Tasks `HandLandmarker`** rend 21 points 3D par main. Le point
**n° 8** est l'extremite de l'index. Le modele `hand_landmarker.task`
(float16) est telecharge au premier lancement.

Le point image est transporte sur la feuille par **la meme homographie** que
l'image : `p_feuille = H · p_image` en coordonnees homogenes
(`cv2.perspectiveTransform`).

**Lissage.** La position brute tremble. Un filtre exponentiel du premier
ordre l'adoucit :

```
   p_lisse(t) = α · p(t) + (1 − α) · p_lisse(t − 1)     avec α = 0,45
```

`α` proche de 1 : reactif mais nerveux. Proche de 0 : doux mais en retard.
Un deplacement de plus de 180 px est considere comme un vrai saut et n'est
pas lisse, pour ne pas trainer derriere un mouvement rapide.

**Mode souris.** `--mouse` remplace MediaPipe par la souris. Utile pour
tester la chaine complete sans main, et comme repli automatique si MediaPipe
ne se charge pas.

---

### Etape 8 — L'appui par maintien, et pourquoi ce n'est pas un contact

Regles implementees :

- le doigt doit rester **0,5 s** sur la meme touche ;
- un deplacement de plus de **28 px** remet le chronometre a zero (le doigt
  tremble toujours un peu : 28 px sur une feuille de 800 px de large) ;
- apres un appui, il faut **quitter la touche pendant au moins 2 images**
  avant de pouvoir reappuyer — sinon un doigt pose declencherait en boucle ;
- un **anneau de progression** se remplit autour du doigt, et un son court
  (880 Hz, 110 ms, synthetise avec numpy, joue par `winsound`) confirme.

> ### Limite principale du projet
>
> **Le maintien n'est pas une detection de contact.** Une camera unique,
> placee au-dessus, n'a aucun moyen de savoir si le doigt **touche** le
> papier ou le **survole a deux centimetres** : la projection est la meme.
> Nous mesurons une immobilite dans le plan de la feuille, pas un contact.
>
> Consequences concretes :
> - survoler une touche en reflechissant declenche un appui non voulu ;
> - il faut attendre 0,5 s par touche, ce qui est lent (delai mesure :
>   **1,83 s** par appui, trajet compris) ;
> - un doigt immobile juste a cote d'une case ne declenche rien, ce qui
>   peut sembler incoherent a l'utilisateur.
>
> C'est un choix assume : le materiel disponible (une webcam) ne permet pas
> mieux de facon fiable. Les pistes pour faire un vrai contact sont en
> section 6.

---

### Etape 9 — Calculer sans `eval()`

`eval("12+7")` fonctionnerait, mais executerait **n'importe quel code**
construit a partir de ce que la camera croit avoir lu. C'est une faille, et
c'est aussi intellectuellement vide.

A la place, trois etapes classiques :

1. **Analyse lexicale** : `"12+7"` → `[num 12] [op +] [num 7]`. Les chiffres
   consecutifs sont regroupes en un seul nombre.
2. **Algorithme de la gare de triage** (shunting-yard, Dijkstra 1961) :
   passage de l'infixe au postfixe (notation polonaise inverse), en
   respectant les priorites (`×` et `÷` avant `+` et `-`) et
   l'associativite a gauche. `2+3×4` → `2 3 4 × +`.
3. **Evaluation sur pile** : on empile les nombres, chaque operateur depile
   deux valeurs et empile le resultat.

**Division par zero** : interceptee avant l'operation, affichee comme le
message « Division par zero ». Aucune exception ne remonte : `safe_evaluate`
ne leve jamais.

La machine a etats gere aussi : `C` efface, `=` calcule, deux operateurs
consecutifs se remplacent, pas d'operateur en tete, chainage a partir d'un
resultat (`12+7=` puis `+1=` donne 20), longueur maximale de 32 symboles.

---

## 3. Tester sans camera

Impossible d'attendre le materiel : tout le projet a ete developpe contre un
**generateur de scenes synthetiques** (`magicpaper/synth.py`), qui fabrique

- une feuille avec grain du papier, cases tracees a main levee (traits
  ondules, coins imparfaits) et symboles manuscrits ;
- une **perspective aleatoire** (la camera n'est jamais exactement
  au-dessus) ;
- un fond de bureau texture, une **ombre portee** floue, un **gradient
  d'eclairage**, un vignettage, du **bruit** et un leger **flou**.

Les videos ajoutent une main stylisee qui se deplace de touche en touche
avec une interpolation douce, dwell sur la touche, puis retour a un point de
repos **hors de la grille** — ce qui garantit que le doigt quitte la touche
entre deux appuis.

### Ce que ces tests mesurent, et ce qu'ils ne mesurent pas

| Teste automatiquement | Non teste automatiquement |
|---|---|
| lecture video, detection de feuille | **MediaPipe sur une vraie main** |
| homographie, redressement | confort reel d'utilisation |
| detection des cases, decoupe | vraie ecriture au feutre |
| CNN, vote, verrouillage | eclairage et camera reels |
| maintien, re-armement | |
| calcul, division par zero | |

**C'est une limite importante et elle est verifiee, pas supposee :**
MediaPipe ne detecte **pas** la main dessinee de synthese (mesure :
`found = False`). Les tests injectent donc la position du doigt
(`ScriptedPointer`), exactement comme MediaPipe la fournirait sur une vraie
video. **Le suivi de main lui-meme ne peut etre evalue qu'avec une camera**
— c'est le role de `tools/live_eval.py` et de `TEST_ME.md`.

### Le test de reference

`tests/test_engine.py::test_bout_en_bout_12_plus_7_egale_19` genere une
video, la rejoue image par image dans le moteur complet et verifie :

- la grille se verrouille **avant** que la main entre dans le champ ;
- les **16 touches** sont lues correctement ;
- les appuis sont exactement `1, 2, +, 7, =` ;
- l'expression vaut `12+7` et le resultat `19`.

Variantes testees de la meme facon : `9−4 = 5`, `3×3 = 9`, `8÷2 = 4`,
`5+5 = 10`, `6÷0 →` message d'erreur, et `7 + C 4 =` qui verifie que `C`
efface bien.

---

## 4. Resultats mesures

> Toutes les valeurs ci-dessous ont ete produites par les commandes
> indiquees, sur cette machine (AMD64, PyTorch CPU, 1 fil de calcul).
> Aucune n'est estimee.

### 4.1 Entrainement

`python -m magicpaper.train --epochs 15 --per-class 1400`

| | |
|---|---|
| Exemples d'entrainement | 22 400 (1400 x 16) |
| Exemples de validation | 4 163 (non augmentes) |
| Parametres | 468 976 |
| Preparation des donnees | 89 s |
| Entrainement (15 epoques) | 499 s (8 min 19 s) |
| **Exactitude de validation** | **99,40 %** |

![Courbes d'entrainement](reports/training_curves.png)

Les courbes de validation sont **au-dessus** des courbes d'entrainement : ce
n'est pas une anomalie. L'entrainement utilise des images augmentees
(bruitees, floutees, deformees), la validation des images propres — plus
faciles. Dropout et BatchNorm se comportent aussi differemment en mode
evaluation.

Exactitude par classe (validation) : `0`, `+`, `-`, `=`, `C` a 100 % ;
la plus basse est `9` a 97,88 %.

![Exactitude par classe](reports/per_class_accuracy.png)

### 4.2 Exactitude du pipeline complet

`python tools/eval_pipeline.py --scenes 60 [--holdout]`

On part d'images de camera synthetiques et on traverse **toute** la chaine :
detection de feuille, homographie, detection des cases, decoupe,
classification. Rien n'est pris directement dans le jeu de donnees.

| Mesure | Symboles dessines par le generateur | **Symboles pris dans la validation** |
|---|---:|---:|
| Scenes | 60 | 60 |
| Feuille trouvee | 60 / 60 | 60 / 60 |
| 16 cases sur 16 | 60 / 60 | 60 / 60 |
| Symboles testes | 960 | 960 |
| **Exactitude** | 100,00 % | **99,17 %** |
| Confiance moyenne | 96,6 % | 94,7 % |

**Le 100 % de la colonne de gauche est optimiste et ne doit pas etre cite
seul** : le generateur qui dessine ces feuilles de test est aussi celui qui
a fourni une partie des donnees d'entrainement. Le modele y reconnait un
style qu'il connait deja.

**La colonne de droite est la mesure honnete** : les symboles proviennent du
lot de **validation**, mis de cote avant l'entrainement (MNIST, HASYv2 et
traces synthetiques jamais vus). 8 erreurs sur 960.

Confusions observees : `0 → 6` (4 fois), `9 → 0`, `8 → 6`, `2 → 3`,
`7 → 2`. Ce sont des confusions plausibles entre formes rondes et fermees.

![Matrice de confusion du pipeline complet](reports/confusion_pipeline_holdout.png)

### 4.3 Les 50 appuis guides (en simulation)

`python tools/live_eval.py --simulate --trials 50`

| | |
|---|---|
| Essais | 50 |
| **Appuis justes** | **50 (100 %)** |
| Appuis faux | 0 |
| Abandons | 0 |
| Delai moyen | **1,832 s** |
| Delai median | 1,85 s |
| Delai min / max | 1,25 s / 2,35 s |

Le delai se decompose en : ~0,5 s de trajet vers la touche, **0,5 s de
maintien obligatoire**, et le temps de reaction de la boucle.

**Ce que cela mesure :** la chaine geometrie → touche → maintien → symbole.
**Ce que cela ne mesure pas :** le suivi de main. Le doigt est simule.
La meme commande **sans** `--simulate` fait la mesure avec la vraie camera ;
c'est l'etape 5 de `TEST_ME.md`.

### 4.4 Geometrie

Sur 40 scenes de synthese (1280 x 720) :

| | |
|---|---|
| Feuille detectee | 40 / 40 |
| Erreur max. sur un coin, en moyenne | **2,82 px** |
| Pire cas | 7,61 px |

### 4.5 Vitesse (processeur, 1 fil)

| Etape | Temps par image |
|---|---:|
| Detection de la feuille | 6,6 ms |
| Redressement (homographie) | 1,3 ms |
| Detection des 16 cases | 7,8 ms |
| CNN sur 16 imagettes | 22,6 ms |
| Suivi de main MediaPipe | 12,1 ms |
| **Phase de recherche** (tout actif) | **24,8 ms** |
| **Grille verrouillee** (geometrie gelee) | **1,2 ms** |

Verrouillage obtenu en **12 images**, soit **0,6 s** a 20 images/s.

Une fois la grille verrouillee, le cout par image tombe a MediaPipe
(12,1 ms) + moteur (1,2 ms) ≈ **13 ms**, soit bien au-dela des 30 images/s
d'une webcam : **l'application est limitee par la camera, pas par le
calcul.**

### 4.6 Robustesse : qu'est-ce qui lache en premier ?

`python tools/robustness.py --scenes 25`

Un seul chiffre obtenu dans de bonnes conditions ne dit rien d'utile. On
degrade donc volontairement les images pour voir **ou se situe la rupture**.

**Flou** (ecart-type du flou gaussien, en pixels) :

| flou σ | feuille trouvee | grille complete | exactitude |
|---:|---:|---:|---:|
| 0,0 | 25/25 | 25/25 | 100 % |
| 0,8 | 25/25 | 25/25 | 100 % |
| 1,5 | 25/25 | 24/25 | 100 % |
| 2,5 | 25/25 | **6/25** | 100 % |
| 4,0 | 25/25 | **0/25** | — |
| 6,0 | 25/25 | **0/25** | — |

**C'est la mise au point qui lache en premier, et elle lache brutalement.**
Entre σ = 1,5 et σ = 2,5 on passe de 24 grilles completes a 6, puis a zero.
La feuille reste trouvee (ses bords sont une grande structure), mais **les
traits des cases disparaissent** : le seuillage adaptatif ne retrouve plus
de contour ferme. Consequence pratique : **une camera bien mise au point est
plus importante qu'un bon eclairage.**

**Bruit** (ecart-type, en niveaux de gris) :

| bruit σ | feuille | grille complete | exactitude |
|---:|---:|---:|---:|
| 0 | 25/25 | 25/25 | 100 % |
| 5 | 25/25 | 25/25 | 100 % |
| 12 | 25/25 | 25/25 | 100 % |
| 20 | 25/25 | 25/25 | 98,5 % |
| 30 | 25/25 | 25/25 | 81,0 % |
| 45 | 25/25 | 25/25 | 70,0 % |

Le bruit se comporte a l'inverse du flou : **la geometrie resiste
completement** (25 grilles sur 25 jusqu'a σ = 45) mais **la reconnaissance
se degrade progressivement**. Pas de rupture : une degradation douce, donc
previsible. En pratique, le bruit vient d'un capteur dans la penombre :
ajouter de la lumiere suffit.

**Perspective** (1,0 = inclinaison nominale) :

| inclinaison | feuille | grille complete | exactitude |
|---:|---:|---:|---:|
| 0,5 | 25/25 | 25/25 | 100 % |
| 1,0 | 25/25 | 25/25 | 100 % |
| 2,0 | 25/25 | 25/25 | 100 % |
| 3,0 | 25/25 | 25/25 | 100 % |
| 4,0 | 25/25 | 24/25 | 100 % |

**La perspective ne pose pratiquement aucun probleme** — ce qui est attendu :
c'est exactement ce que l'homographie corrige, et elle le fait exactement.
Il n'est donc pas necessaire de placer la camera parfaitement a la verticale.

**Resume pour l'utilisateur :** soignez la **mise au point** avant tout ;
ajoutez de la **lumiere** si l'image est bruitee ; ne vous inquietez pas de
l'**angle** de la camera.

### 4.7 Tests automatiques

`python -m pytest tests` → **269 tests, 269 reussis**, en 43 s.

| Fichier | Ce qu'il couvre |
|---|---|
| `test_calculator.py` | analyse lexicale, NPI, division par zero, machine a etats |
| `test_strokes.py` | les 16 glyphes, cadrage, reproductibilite |
| `test_sheet.py` | ordre des coins, detection, homographie aller-retour |
| `test_boxes.py` | 16 cases sur 10 scenes, **conservation des proportions** |
| `test_datasets.py` | normalisation, augmentation, equilibrage |
| `test_model.py` | formes, sauvegarde/rechargement, gradients |
| `test_classify.py` | reconnaissance des 16 classes, feuille complete |
| `test_layout.py` | verrouillage, vote, main visible, correction |
| `test_press.py` | 0,5 s, re-armement, tremblement, glissement |
| `test_hands.py` | chargement MediaPipe, robustesse, lissage |
| `test_engine.py` | **`12+7 = 19`** et 6 autres scenarios complets |
| `test_synth.py`, `test_capture.py` | generateur, lecture video, horloge |
| `test_tools.py` | capture d'ecriture, protocole d'evaluation |
| `test_ui.py`, `test_charts.py` | surcouche, graphiques |

---

## 5. Limites

1. **Le maintien n'est pas un contact.** Detaille en section 2, etape 8.
   C'est la limite structurelle du projet.

2. **Tous les chiffres viennent d'images de synthese.** Le generateur imite
   perspective, ombres, eclairage, bruit et flou, mais il n'imite pas tout :
   reflets speculaires sur le papier, flou de bouge, balance des blancs,
   compression de la webcam, feutre qui bave. **L'exactitude reelle sera
   inferieure a 99,17 %.** Seul `TEST_ME.md` donnera le vrai chiffre.

3. **Le suivi de main n'est pas teste automatiquement**, faute de vraie
   main. Verifie : MediaPipe ne voit pas la main de synthese.

4. **Les touches doivent avoir des tailles comparables.** Le filtre a
   0,40–1,85 fois l'aire mediane rejette une touche deux fois plus large
   (un `=` allonge comme sur une vraie calculatrice).

5. **Les cases doivent etre separees.** Si deux cadres se touchent, elles
   fusionnent. Le filtre anti-fusion recupere la plupart des cas, pas tous.

6. **La feuille doit etre entierement visible**, a plat, les 4 coins dans le
   champ. Un coin hors champ oblige a passer par les 4 clics manuels.

7. **Une seule main suivie** (`num_hands = 1`), et le bout de l'index
   uniquement.

8. **16 classes seulement.** Ni parentheses, ni virgule, ni nombres
   negatifs saisis directement (`calculator.py` sait traiter les
   parentheses, mais aucune touche ne les porte).

9. **Pas de detection de changement de feuille.** Si vous remplacez la
   feuille sans appuyer sur `r`, l'ancienne grille reste verrouillee.

10. **Son limite a Windows** (`winsound`). Ailleurs, l'application marche
    sans son.

---

## 6. Pistes pour aller plus loin

**Pour un vrai contact — le point le plus important.**

- **Ombre du doigt.** Avec un eclairage lateral fixe, la distance entre le
  bout du doigt et son ombre diminue jusqu'a s'annuler au contact. Mesurable
  avec une seule camera ; c'est la piste la plus realiste ici.
- **Deuxieme camera** ou camera de profondeur (RealSense, Kinect) : la
  hauteur du doigt devient une mesure directe.
- **Variation de couleur de l'ongle.** Au contact, l'ongle blanchit sous la
  pression. Detectable, mais fragile selon la personne.

**Pour la reconnaissance.**

- Reentrainer avec **votre** ecriture (`retrain.bat`) : c'est de loin le
  gain le plus rapide.
- Adaptation de domaine : entrainer le reseau a ignorer le style d'ecriture
  (adversarial domain adaptation) pour mieux passer du synthetique au reel.
- Rendre le classifieur conscient de la grille : un `+` isole au milieu de
  chiffres est plus probablement un operateur. Un modele de langage trivial
  sur la disposition des calculatrices usuelles aiderait.

**Pour l'ergonomie.**

- Appui par **geste** (pliure rapide de l'index) plutot que par maintien :
  plus rapide, et detectable avec les 21 points de MediaPipe.
- Suivi de la feuille **image par image** (flot optique sur les coins)
  plutot que re-detection, pour tolerer une feuille qui glisse.
- Ajouter des touches : parentheses, virgule, memoire.

**Pour la robustesse.**

- Reconnaitre la grille avec un modele dedie (detection d'objets leger)
  plutot que par des regles geometriques.
- Detecter automatiquement qu'on a change de feuille (comparaison de
  l'image redressee).

---

## 7. Conclusion

La chaine complete fonctionne de bout en bout, sans camera, et de facon
reproductible : une video de synthese entre, `12 + 7 = 19` sort, et les
269 tests le verifient a chaque execution.

Les mesures sont bonnes — 99,40 % en validation, 99,17 % a travers le
pipeline complet sur des images jamais vues, 50 appuis guides sur 50 — mais
elles portent sur des images de synthese. Les deux inconnues reelles sont
**le suivi de main sur une vraie main** et **l'ecriture au feutre sur du
vrai papier**. Les deux outils pour les lever sont fournis
(`tools/live_eval.py` et `retrain.bat`), et la marche a suivre est dans
`TEST_ME.md`.

Enfin, la limite la plus honnete est aussi la plus simple a enoncer : **ce
programme ne detecte pas un contact, il detecte une immobilite.** Tout le
reste en decoule — le delai de 0,5 s, les appuis involontaires en survolant,
et la liste des pistes de la section 6.
