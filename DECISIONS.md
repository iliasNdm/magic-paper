# Journal des decisions techniques

Ce fichier liste les choix faits pendant le developpement, avec leur raison.
Il est ecrit au fil de l'eau : chaque entree correspond a un probleme reel
rencontre, pas a une decision theorique.

---

## 1. Environnement

**Python 3.12 dans un venv local (`.venv`).**
Demande dans le cahier des charges. Trouve sur la machine via `py -3.12`.
`run.bat` cherche automatiquement 3.12, puis 3.11, 3.13, 3.10.

**PyTorch CPU uniquement** (`--index-url https://download.pytorch.org/whl/cpu`).
Pas de GPU sur la machine cible ; la roue CPU est beaucoup plus legere
(~200 Mo contre ~2,5 Go) et le modele est assez petit pour s'entrainer en
7 minutes sur processeur.

**Versions installees reellement** : torch 2.16.0+cpu, opencv-python 5.1.0,
mediapipe 1.5.0, numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0.

**Son : `winsound` (bibliotheque standard), pas de dependance audio.**
`sounddevice` arrive comme dependance de MediaPipe mais n'est pas utilise.
Les sons sont synthetises avec numpy, ecrits en WAV, joues en asynchrone.
Sur un systeme non-Windows le son se desactive tout seul : rien ne plante.

---

## 2. Disposition du clavier : une grille 4 x 4

```
7  8  9  ÷
4  5  6  ×
1  2  3  -
C  0  =  +
```

16 cases pour exactement 16 classes. Avantage : chaque classe apparait une
fois sur une seule feuille, donc **un appui sur ESPACE dans l'outil de
capture = 16 exemples etiquetes**. C'est ce qui rend le reentrainement avec
votre ecriture rapide.

---

## 3. Donnees : ce que HASYv2 contient vraiment

HASYv2 a bien ete telecharge (168 233 images, Zenodo 259444). En comptant
les etiquettes LaTeX utiles :

| classe | etiquette HASYv2 | exemplaires |
|---|---|---|
| `+` | `+`        | 90 |
| `-` | `-`        | 118 |
| `x` | `\times`   | 1509 |
| `/` | `\div`     | 335 |
| `=` | *(aucune)* | **0** |
| `C` | `C` + `c`  | 134 + 67 |

**Le signe `=` est totalement absent de HASYv2.** (`\equiv`, qui est le
symbole a trois barres, existe mais ne convient pas ; aucune etiquette ne
contient `=`.) `+`, `-` et `C` sont presents mais trop rares.

**Decision :** generer des traces synthetiques (`magicpaper/strokes.py`) pour
completer. Chaque symbole est decrit par des traits vectoriels, bruites puis
lisses par une interpolation de Catmull-Rom et traces avec une epaisseur
variable. Resultat : 1400 exemples par classe, dont 100 % synthetiques pour
`=`, 94 % pour `+`, 92 % pour `-`, 86 % pour `C`, 76 % pour `÷`, et 35 %
(plancher volontaire) pour les chiffres et `×`.

**Pourquoi un plancher de 35 % de synthetique meme quand les donnees
existent :** MNIST et HASYv2 sont ecrits au stylo fin sur tablette ; la
camera voit du feutre epais sur du papier. Melanger les deux styles evite
que le modele n'apprenne que le style du jeu de donnees.

---

## 4. Normalisation : le meme code a l'entrainement et devant la camera

`boxes.normalize_symbol()` est utilise **aux deux bouts** : pour preparer
MNIST/HASYv2/synthetique, et pour decouper une case vue par la camera.
Meme recadrage sur l'encre, meme mise a l'echelle **a proportions
constantes** (le grand cote fait 20 px dans une image 28 x 28), meme
recentrage sur le centre de masse.

C'est la decision la plus importante du projet : si l'entrainement et
l'inference ne voient pas la meme chose, rien ne marche, quelle que soit la
qualite du reseau.

**Proportions conservees** : un `1` reste fin, un `0` reste rond. Etirer
chaque symbole pour remplir un carre detruirait l'information qui distingue
`1` de `0`.

---

## 5. Detection de la feuille : deux strategies, pas une

`sheet.detect_sheet()` essaie successivement :
1. seuillage d'Otsu (la feuille est la grande zone claire) ;
2. contours de Canny + fermeture morphologique.

Une seule strategie echoue trop souvent : Otsu rate une feuille sur fond
clair, Canny rate une feuille a faible contraste. On garde le meilleur
quadrilatere des deux.

**Garde-fou ajoute apres un test :** un quadrilatere qui couvre plus de 96 %
de l'image est rejete. Sur une image unie (mur, objectif bouche), Otsu
renvoyait l'image entiere comme "feuille".

---

## 6. Detection des cases : filtres geometriques ajoutes apres mesure

Premiere version : seuillage adaptatif + `findContours` + filtres aire /
rapport d'aspect / presence d'un enfant dans la hierarchie. Resultat mesure :
**16 a 18 cases detectees au lieu de 16**. Deux faux positifs identifies :

- le **trou interieur d'un `0`** dessine (petit rectangle, aire ~0,09 x la
  mediane) ;
- **deux cases fusionnees** quand les traits dessines a la main se touchent
  (aire ~2 x la mediane).

Deux filtres ajoutes :
1. `_drop_merged()` : une case qui en contient deux autres plus petites est
   une fusion, on la supprime ;
2. `_filter_by_median_size()` : on garde les aires comprises entre 0,40 et
   1,85 fois la mediane. Les touches d'une calculatrice dessinee ont des
   tailles comparables ; c'est une hypothese forte mais vraie ici.

Resultat apres correction : **16/16 cases sur 60 scenes sur 60**.
*Limite assumee* : une disposition avec une touche deux fois plus large
(un `=` allonge, comme sur une vraie calculatrice) serait rejetee.

---

## 7. Verrouillage de la grille : vote + absence de main

Demande : "verrouiller quand c'est stable et qu'aucune main n'est visible".

- **stable** = meme nombre de cases et centres a moins de 12 px pendant 12
  images consecutives (0,6 s a 20 images/s) ;
- **aucune main** = la source de pointage ne signale rien, ou signale un
  pointeur qui ne cache pas la feuille (la souris ne cache rien).

Pendant la stabilisation, on **accumule les votes** du classifieur image
apres image. Le symbole retenu est celui dont la somme des confiances est la
plus grande : une erreur isolee sur une image est corrigee par les autres.

La confiance affichee est `confiance moyenne du gagnant x taux d'accord`.
Une touche sur laquelle le modele hesite reste donc marquee en rouge
(incertaine) meme apres plusieurs images : c'est l'indice visuel qui vous
dit ou cliquer pour corriger.

---

## 8. Le bug le plus important : la main deplace la grille

Trouve par le test de bout en bout, pas a la lecture du code.

**Symptome :** la sequence `1 2 + 7 =` donnait `42+7 = 49`. Le premier appui
touchait `4` au lieu de `1` — exactement une ligne trop haut.

**Cause :** la main qui survole la feuille coupe un bord ou un coin. La
detection renvoyait alors un quadrilatere legerement faux, donc une
homographie fausse, donc **toute la grille decalee** sous le doigt.

**Correction :** `engine._update_homography()` **gele la geometrie des qu'une
main est visible**. La feuille ne bouge pas pendant qu'on s'en sert ; elle
n'est re-mesuree que quand le champ est degage. Effet secondaire agreable :
le cout par image tombe de 26 ms a 1,3 ms pendant l'utilisation.

Apres correction : `12+7 = 19`.

---

## 9. Appui par maintien (dwell)

- 0,5 s d'immobilite sur une touche ;
- tolerance de 28 px (le doigt tremble toujours un peu) ;
- il faut **quitter** la touche pendant au moins 2 images avant de pouvoir
  reappuyer, sinon un doigt pose declencherait en boucle ;
- un deplacement superieur a la tolerance remet le chronometre a zero.

**Ce n'est pas une detection de contact.** La camera, seule et vue de
dessus, ne peut pas savoir si le doigt touche le papier ou le survole a
2 cm. Limite assumee, documentee dans `RAPPORT.md`.

---

## 10. Pas de `eval()`

`calculator.py` fait une analyse lexicale, puis l'algorithme de la gare de
triage (shunting-yard) vers une notation polonaise inverse, puis une
evaluation sur pile. La division par zero est interceptee et affichee comme
message, pas comme exception. `eval()` executerait du code arbitraire a
partir de ce que la camera croit avoir lu : inacceptable.

---

## 11. Architecture testable : moteur separe de l'affichage

`MagicPaperEngine.process(frame, now, pointer)` ne connait ni fenetre ni
camera. L'affichage (`app.py`, `ui.py`) est au-dessus. Les sources de
pointage sont interchangeables :

| source | usage |
|---|---|
| `HandPointer` | MediaPipe, le vrai doigt |
| `MousePointer` | mode souris |
| `ScriptedPointer` | trajectoire connue, pour les tests |

C'est ce qui permet de tester tout le pipeline sans camera ni main.

---

## 12. Tests sans camera : images de synthese

`magicpaper/synth.py` fabrique des photos de feuilles : papier avec grain,
cases tracees a main levee, symboles manuscrits, puis perspective aleatoire,
fond de bureau, ombre portee, eclairage non uniforme, vignettage, bruit et
flou. Les videos ajoutent une main stylisee qui se deplace de touche en
touche, avec un temps de repos hors grille entre deux appuis.

**Honnetete sur ce que cela teste et ne teste pas :**
- testes : lecture video, detection de feuille, homographie, detection des
  cases, decoupe, CNN, verrouillage, maintien, calcul ;
- **non teste : MediaPipe sur une vraie main.** Verifie
  experimentalement : MediaPipe ne detecte PAS la main dessinee de
  synthese (`found = False`). Les tests injectent donc la position du doigt
  directement (`ScriptedPointer`), comme le ferait MediaPipe sur une vraie
  video. Le suivi reel ne peut etre mesure qu'avec une camera :
  `tools/live_eval.py` est fait pour ca.

---

## 13. Deux mesures d'exactitude, pas une

- **Scenes dessinees avec `render_glyph`** : 100,00 % sur 960 symboles.
  **Ce chiffre est optimiste** : le generateur qui dessine les feuilles de
  test est aussi celui qui a fourni une partie des donnees d'entrainement.
- **Scenes dessinees avec les images de VALIDATION** (MNIST/HASYv2/
  synthetique mis de cote avant l'entrainement) : **99,17 %** sur 960
  symboles. C'est le chiffre a retenir.

Les deux sont dans `reports/eval_pipeline.json` et
`reports/eval_pipeline_holdout.json`.

---

## 14. Petits choix

- **Feuille redressee en 800 x 1130 px** (rapport A4 portrait). Assez grand
  pour que les symboles fassent ~100 px, assez petit pour rester rapide.
- **Correction d'une touche** : clic gauche pour la selectionner puis on
  tape le bon symbole au clavier ; clic droit pour faire defiler les 16
  symboles. Une correction manuelle gagne toujours sur les votes.
- **Horloge logique** (`VideoSource.timestamp()`) : temps reel pour une
  camera, temps **video** pour un fichier. Sans cela, rejouer une video plus
  vite que le temps reel fausserait le maintien de 0,5 s.
- **Suite de tests** : 269 tests, dont le test de reference `12+7 = 19`.
- **Mode piano** ajoute une fois tout le reste fonctionnel, comme demande.
  Gamme de do majeur sur deux octaves, dans l'ordre de lecture de la grille.

---

## 15. Mesurer la rupture, pas seulement le meilleur cas

Un seul chiffre obtenu dans de bonnes conditions ne dit rien d'utile. J'ai
donc ajoute `tools/robustness.py`, qui degrade volontairement les images.

Resultat le plus utile du projet apres le bug de la section 8 :

- **flou** : rupture brutale entre σ = 1,5 (24 grilles / 25) et σ = 2,5
  (6 / 25), puis zero a σ = 4. La feuille reste trouvee, mais les traits des
  cases disparaissent ;
- **bruit** : la geometrie ne bouge pas (25 / 25 jusqu'a σ = 45), seule la
  reconnaissance se degrade, et progressivement (100 % → 70 %) ;
- **perspective** : aucun effet mesurable jusqu'a 4 fois l'inclinaison
  nominale.

**Conclusion contre-intuitive, repercutee dans `TEST_ME.md` :** pour ce
systeme, la **mise au point** compte plus que l'eclairage, et **l'angle de
la camera ne compte presque pas**.

---

## 16. Un entrainement d'essai a ecrase les graphiques de reference

`train()` ecrivait toujours dans `reports/`. Un entrainement de
verification a 2 epoques a donc remplace les courbes et la matrice de
confusion de l'entrainement de reference, ainsi que `data/dataset.npz` dont
depend l'evaluation sur donnees de validation.

**Correction :** un entrainement dont `--out` n'est pas le modele de
reference ecrit desormais ses graphiques dans `reports/essai_<nom>/` et son
cache dans un fichier separe. Un test (`test_charts.py`) verrouille ce
comportement.

Le modele de reference a ete reentraine entierement : il redonne **exactement**
les memes chiffres (99,40 %, memes valeurs epoque par epoque), ce qui
confirme au passage que l'entrainement est **deterministe**.

---

## 17. Ce qui n'a pas ete fait, et pourquoi

- **Pas de detection de contact reelle** (ombre du doigt, stereo, capteur de
  profondeur) : hors du materiel disponible. Voir "pistes" dans `RAPPORT.md`.
- **Pas de disposition libre** : la grille doit avoir des touches de taille
  comparable (voir section 6).
- **Pas de `git push`** : interdit par la consigne. Commits locaux seulement.
