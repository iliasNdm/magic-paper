"""Evaluation d'une expression arithmetique sans eval().

Tokenisation, puis shunting-yard vers la notation polonaise inverse, puis
evaluation sur pile.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

OPERATORS = {
    "+": (1, "left"),
    "-": (1, "left"),
    "x": (2, "left"),
    "/": (2, "left"),
}

DIGITS = set("0123456789")


class CalculatorError(Exception):
    """Expression invalide ou operation impossible."""


def tokenize(expr: str) -> List[Tuple[str, str]]:
    """Transforme '12+7' en [('num','12'), ('op','+')]."""
    tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in DIGITS:
            j = i
            while j < n and expr[j] in DIGITS:
                j += 1
            tokens.append(("num", expr[i:j]))
            i = j
            continue
        if ch in OPERATORS:
            tokens.append(("op", ch))
            i += 1
            continue
        if ch in "()":
            tokens.append(("paren", ch))
            i += 1
            continue
        raise CalculatorError(f"Symbole inconnu : {ch!r}")
    return tokens


def to_rpn(tokens: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Shunting-yard : infixe -> postfixe."""
    out: List[Tuple[str, str]] = []
    stack: List[Tuple[str, str]] = []
    for kind, value in tokens:
        if kind == "num":
            out.append((kind, value))
        elif kind == "op":
            prec, assoc = OPERATORS[value]
            while stack and stack[-1][0] == "op":
                top_prec, _ = OPERATORS[stack[-1][1]]
                if top_prec > prec or (top_prec == prec and assoc == "left"):
                    out.append(stack.pop())
                else:
                    break
            stack.append((kind, value))
        elif kind == "paren":
            if value == "(":
                stack.append((kind, value))
            else:
                while stack and stack[-1] != ("paren", "("):
                    out.append(stack.pop())
                if not stack:
                    raise CalculatorError("Parenthese fermante sans ouvrante")
                stack.pop()
    while stack:
        top = stack.pop()
        if top[0] == "paren":
            raise CalculatorError("Parenthese ouvrante jamais fermee")
        out.append(top)
    return out


def eval_rpn(rpn: List[Tuple[str, str]]) -> float:
    stack: List[float] = []
    for kind, value in rpn:
        if kind == "num":
            stack.append(float(value))
        else:
            if len(stack) < 2:
                raise CalculatorError("Operateur sans assez d'operandes")
            b = stack.pop()
            a = stack.pop()
            if value == "+":
                stack.append(a + b)
            elif value == "-":
                stack.append(a - b)
            elif value == "x":
                stack.append(a * b)
            elif value == "/":
                if b == 0:
                    raise CalculatorError("Division par zero")
                stack.append(a / b)
    if len(stack) != 1:
        raise CalculatorError("Expression incomplete")
    return stack[0]


def evaluate(expr: str) -> float:
    """Leve CalculatorError si l'expression est invalide."""
    if not expr.strip():
        raise CalculatorError("Expression vide")
    return eval_rpn(to_rpn(tokenize(expr)))


def format_result(value: float) -> str:
    if value != value or value in (float("inf"), float("-inf")):
        return "Erreur"
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text


def safe_evaluate(expr: str) -> Tuple[Optional[float], str]:
    """Version qui ne leve jamais : renvoie (valeur|None, texte a afficher)."""
    try:
        value = evaluate(expr)
    except CalculatorError as exc:
        return None, str(exc)
    except (ValueError, OverflowError, ZeroDivisionError) as exc:
        return None, f"Erreur : {exc}"
    return value, format_result(value)


class Expression:
    def __init__(self, max_len: int = 32) -> None:
        self.max_len = max_len
        self.text = ""
        self.result_text = ""
        self.error = ""

    def clear(self) -> None:
        self.text = ""
        self.result_text = ""
        self.error = ""

    def press(self, symbol: str) -> None:
        """Ne leve jamais d'exception."""
        if symbol == "C":
            self.clear()
            return
        if symbol == "=":
            if not self.text:
                return
            value, text = safe_evaluate(self.text)
            if value is None:
                self.error = text
                self.result_text = ""
            else:
                self.error = ""
                self.result_text = text
            return
        # apres un resultat : un operateur enchaine dessus, un chiffre recommence
        if self.result_text and not self.error:
            if symbol in OPERATORS:
                self.text = self.result_text
            else:
                self.text = ""
            self.result_text = ""
        self.error = ""
        if len(self.text) >= self.max_len:
            return
        # deux operateurs colles : le 2e remplace le 1er
        if symbol in OPERATORS and self.text and self.text[-1] in OPERATORS:
            self.text = self.text[:-1] + symbol
            return
        if symbol in OPERATORS and not self.text:
            return  # pas d'operateur en tete
        self.text += symbol

    def display(self) -> str:
        from .config import pretty
        return "".join(pretty(c) for c in self.text)

    def display_result(self) -> str:
        if self.error:
            return self.error
        return self.result_text
