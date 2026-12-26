"""Tests de l'appui par maintien (dwell)."""
from magicpaper.press import DwellPress, PressEvent


def maintenir(d, index, point, debut, duree, pas=0.05, symbole="7"):
    """Simule un doigt immobile et renvoie les evenements declenches."""
    events = []
    t = debut
    while t < debut + duree:
        e = d.update(index, point, t, symbole)
        if e:
            events.append(e)
        t += pas
    return events, t


def test_declenche_apres_la_duree_demandee():
    d = DwellPress(dwell_seconds=0.5)
    events, _ = maintenir(d, 0, (10.0, 10.0), 0.0, 0.8)
    assert len(events) == 1
    assert 0.5 <= events[0].dwell_seconds < 0.6


def test_ne_declenche_pas_trop_tot():
    d = DwellPress(dwell_seconds=0.5)
    events, _ = maintenir(d, 0, (10.0, 10.0), 0.0, 0.45)
    assert events == []


def test_un_seul_appui_tant_quon_ne_quitte_pas():
    d = DwellPress(dwell_seconds=0.5)
    events, _ = maintenir(d, 0, (10.0, 10.0), 0.0, 3.0)
    assert len(events) == 1, "le doigt pose ne doit pas repeter l'appui"


def test_il_faut_quitter_la_touche_pour_reappuyer():
    d = DwellPress(dwell_seconds=0.5, release_frames=2)
    e1, t = maintenir(d, 0, (10.0, 10.0), 0.0, 0.8)
    for _ in range(3):                       # le doigt sort
        d.update(-1, None, t)
        t += 0.05
    e2, _ = maintenir(d, 0, (10.0, 10.0), t, 0.8)
    assert len(e1) == 1 and len(e2) == 1


def test_changer_de_touche_remet_le_chrono_a_zero():
    d = DwellPress(dwell_seconds=0.5)
    e1, t = maintenir(d, 0, (10.0, 10.0), 0.0, 0.3)
    e2, t = maintenir(d, 1, (90.0, 10.0), t, 0.3)
    assert e1 == [] and e2 == []             # 0,3 s sur chacune : rien


def test_bouger_annule_le_maintien():
    d = DwellPress(dwell_seconds=0.5, move_tolerance=10.0)
    t = 0.0
    events = []
    for i in range(20):                      # le doigt glisse sans s'arreter
        e = d.update(0, (10.0 + i * 6.0, 10.0), t, "7")
        if e:
            events.append(e)
        t += 0.05
    assert events == []


def test_petit_tremblement_tolere():
    d = DwellPress(dwell_seconds=0.5, move_tolerance=28.0)
    t = 0.0
    events = []
    for i in range(16):                      # +/- 3 px : c'est du tremblement
        x = 10.0 + (3.0 if i % 2 else -3.0)
        e = d.update(0, (x, 10.0), t, "7")
        if e:
            events.append(e)
        t += 0.05
    assert len(events) == 1


def test_progression_entre_0_et_1():
    d = DwellPress(dwell_seconds=0.5)
    d.update(0, (10.0, 10.0), 0.0, "7")
    d.update(0, (10.0, 10.0), 0.25, "7")
    assert 0.4 < d.progress < 0.6
    d.update(0, (10.0, 10.0), 0.5, "7")
    assert d.progress == 1.0


def test_hors_touche_ne_declenche_rien():
    d = DwellPress(dwell_seconds=0.5)
    for i in range(30):
        assert d.update(-1, None, i * 0.05) is None


def test_reset():
    d = DwellPress(dwell_seconds=0.5)
    maintenir(d, 0, (10.0, 10.0), 0.0, 0.8)
    d.reset()
    assert d.active_index == -1 and d.armed and d.progress == 0.0


def test_event_contient_le_symbole():
    d = DwellPress(dwell_seconds=0.5)
    events, _ = maintenir(d, 3, (10.0, 10.0), 0.0, 0.8, symbole="+")
    assert isinstance(events[0], PressEvent)
    assert events[0].symbol == "+" and events[0].key_index == 3
