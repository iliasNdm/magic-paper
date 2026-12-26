"""Tests du verrouillage de la grille et de la correction manuelle."""
from magicpaper.boxes import Box
from magicpaper.layout import Key, LayoutTracker


def grille(n=4, decalage=0.0):
    """Une grille n x n de cases, eventuellement decalee."""
    return [Box(int(50 + c * 120 + decalage), int(50 + r * 120 + decalage),
                100, 100)
            for r in range(n) for c in range(n)]


def predictions(symboles, confiance=0.9):
    return [(s, confiance) for s in symboles]


SYMBOLES = ["7", "8", "9", "/", "4", "5", "6", "x",
            "1", "2", "3", "-", "C", "0", "=", "+"]


def test_verrouillage_apres_n_images():
    t = LayoutTracker(lock_frames=5)
    boxes = grille()
    verrouille = [t.update(boxes, predictions(SYMBOLES)) for _ in range(6)]
    assert t.locked
    assert verrouille.count(True) == 1, "le verrouillage ne doit arriver qu'une fois"


def test_pas_de_verrouillage_si_la_grille_bouge():
    t = LayoutTracker(lock_frames=5)
    for i in range(12):
        t.update(grille(decalage=i * 40), predictions(SYMBOLES))
    assert not t.locked


def test_pas_de_verrouillage_si_une_main_est_visible():
    t = LayoutTracker(lock_frames=5)
    for _ in range(20):
        t.update(grille(), predictions(SYMBOLES), hand_visible=True)
    assert not t.locked


def test_la_main_fait_reculer_la_progression():
    t = LayoutTracker(lock_frames=10)
    for _ in range(4):
        t.update(grille(), predictions(SYMBOLES))
    avant = t.stable_count
    for _ in range(2):
        t.update(grille(), predictions(SYMBOLES), hand_visible=True)
    assert t.stable_count < avant


def test_petit_tremblement_tolere():
    t = LayoutTracker(lock_frames=5, tolerance=12.0)
    for i in range(8):
        t.update(grille(decalage=(2 if i % 2 else -2)), predictions(SYMBOLES))
    assert t.locked


def test_vote_majoritaire_corrige_une_erreur():
    t = LayoutTracker(lock_frames=50)
    boxes = grille()
    bons = predictions(SYMBOLES, 0.9)
    faux = predictions(["3"] + SYMBOLES[1:], 0.6)
    t.update(boxes, faux)
    for _ in range(5):
        t.update(boxes, bons)
    assert t.keys[0].symbol == "7", "le vote doit l'emporter sur une erreur isolee"


def test_confiance_faible_marquee_incertaine():
    k = Key(box=Box(0, 0, 10, 10))
    k.add_vote("8", 0.2)
    assert k.uncertain
    k2 = Key(box=Box(0, 0, 10, 10))
    k2.add_vote("8", 0.95)
    assert not k2.uncertain


def test_correction_manuelle_gagne_toujours():
    t = LayoutTracker(lock_frames=3)
    boxes = grille()
    for _ in range(4):
        t.update(boxes, predictions(SYMBOLES))
    assert t.correct(0, "5")
    assert t.keys[0].symbol == "5"
    assert t.keys[0].corrected
    assert t.keys[0].confidence == 1.0
    # un vote ulterieur ne doit plus rien changer
    t.keys[0].add_vote("7", 0.99)
    assert t.keys[0].symbol == "5"


def test_correction_refuse_symbole_inconnu():
    t = LayoutTracker(lock_frames=1)
    t.update(grille(), predictions(SYMBOLES))
    assert not t.correct(0, "@")
    assert not t.correct(999, "5")


def test_cycle_symbole():
    t = LayoutTracker(lock_frames=1)
    t.update(grille(), predictions(SYMBOLES))
    t.correct(0, "0")
    assert t.cycle_symbol(0, 1) == "1"
    assert t.cycle_symbol(0, -1) == "0"


def test_touche_sous_le_doigt():
    t = LayoutTracker(lock_frames=1)
    t.update(grille(), predictions(SYMBOLES))
    assert t.index_at(100, 100) == 0          # premiere case : 50..150
    assert t.index_at(5, 5) == -1
    assert t.key_at(100, 100).symbol == "7"


def test_deverrouillage():
    t = LayoutTracker(lock_frames=2)
    for _ in range(3):
        t.update(grille(), predictions(SYMBOLES))
    assert t.locked
    t.unlock()
    assert not t.locked and t.keys == []


def test_progression_et_statut():
    t = LayoutTracker(lock_frames=10)
    assert t.status() == "RECHERCHE"
    for _ in range(5):
        t.update(grille(), predictions(SYMBOLES))
    assert 0 < t.progress < 1
    assert "STABILISATION" in t.status()
    for _ in range(10):
        t.update(grille(), predictions(SYMBOLES))
    assert t.status() == "VERROUILLE" and t.progress == 1.0


def test_to_dict():
    t = LayoutTracker(lock_frames=1)
    t.update(grille(), predictions(SYMBOLES))
    d = t.to_dict()
    assert len(d["keys"]) == 16 and "symbol" in d["keys"][0]
