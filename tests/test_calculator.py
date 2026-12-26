"""Tests de l'evaluation d'expressions (sans eval())."""
import pytest

from magicpaper.calculator import (CalculatorError, Expression, evaluate,
                                   format_result, safe_evaluate, to_rpn,
                                   tokenize)


def test_tokenize_groupe_les_chiffres():
    assert tokenize("12+7") == [("num", "12"), ("op", "+"), ("num", "7")]
    assert tokenize("100") == [("num", "100")]


def test_tokenize_refuse_symbole_inconnu():
    with pytest.raises(CalculatorError):
        tokenize("1&2")


def test_rpn_respecte_les_priorites():
    rpn = to_rpn(tokenize("2+3x4"))
    assert [v for _, v in rpn] == ["2", "3", "4", "x", "+"]


@pytest.mark.parametrize("expr,attendu", [
    ("12+7", 19), ("2x3", 6), ("9-4", 5), ("8/2", 4),
    ("2+3x4", 14), ("10-2-3", 5), ("100/4", 25), ("7", 7),
])
def test_evaluation(expr, attendu):
    assert evaluate(expr) == pytest.approx(attendu)


def test_division_par_zero_ne_plante_pas():
    valeur, texte = safe_evaluate("8/0")
    assert valeur is None
    assert "zero" in texte.lower()


def test_expression_vide_et_incomplete():
    assert safe_evaluate("")[0] is None
    assert safe_evaluate("5+")[0] is None


def test_format_result():
    assert format_result(19.0) == "19"
    assert format_result(2.5) == "2.5"
    assert format_result(1 / 3).startswith("0.3333")


def test_machine_12_plus_7_egale_19():
    """Le scenario de reference du projet."""
    e = Expression()
    for symbole in "12+7=":
        e.press(symbole)
    assert e.text == "12+7"
    assert e.result_text == "19"
    assert e.display() == "12+7"


def test_touche_C_efface():
    e = Expression()
    for s in "12+7=":
        e.press(s)
    e.press("C")
    assert e.text == "" and e.result_text == ""


def test_pas_deux_operateurs_colles():
    e = Expression()
    for s in "5+x":
        e.press(s)
    assert e.text == "5x"


def test_pas_doperateur_en_tete():
    e = Expression()
    e.press("+")
    assert e.text == ""


def test_chainage_apres_resultat():
    e = Expression()
    for s in "12+7=":
        e.press(s)
    e.press("+")            # on continue a partir de 19
    e.press("1")
    e.press("=")
    assert e.result_text == "20"


def test_nouveau_calcul_apres_resultat():
    e = Expression()
    for s in "12+7=":
        e.press(s)
    e.press("5")            # un chiffre repart de zero
    assert e.text == "5"


def test_division_par_zero_dans_la_machine():
    e = Expression()
    for s in "8/0=":
        e.press(s)
    assert e.result_text == ""
    assert "zero" in e.display_result().lower()


def test_longueur_maximale():
    e = Expression(max_len=5)
    for _ in range(20):
        e.press("1")
    assert len(e.text) == 5


def test_affichage_jolis_symboles():
    e = Expression()
    for s in "6/2":
        e.press(s)
    assert "÷" in e.display()
