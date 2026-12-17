"""Normalisation du texte avant indexation et avant recherche.

Pourquoi ? En arabe, un même mot peut s'écrire de plusieurs façons :
avec ou sans voyelles courtes (tashkeel), avec un tatweel décoratif (ـ),
avec différentes formes de alef (أ إ آ ٱ), etc. Ces variantes n'ont pas
de sens différent mais produisent des chaînes différentes. On les unifie
pour que la requête et le document « se ressemblent » davantage.

La normalisation s'applique au texte indexé ET aux requêtes.
Le texte original est conservé séparément pour l'affichage et les citations.
"""
from __future__ import annotations

import re
import unicodedata

# Diacritiques arabes (tashkeel) : fathatan .. sukun, shadda, alef suscrite,
# plus les marques coraniques usuelles.
_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06DC\u06DF-\u06E8\u06EA-\u06ED]")
_TATWEEL = "\u0640"
# Formes de alef à unifier vers le alef nu (ا).
_ALEF_VARIANTS = re.compile(r"[\u0622\u0623\u0625\u0671]")  # آ أ إ ٱ
_SPACES = re.compile(r"\s+")


def normalize_arabic(text: str, ta_marbuta: bool = True) -> str:
    """Normalise un texte arabe.

    Étapes : NFKC, suppression du tashkeel et du tatweel, unification des
    alef, ى -> ي, et (optionnellement) ة -> ه.

    >>> normalize_arabic("مَدْرَسَةٌ")
    'مدرسه'
    """
    text = unicodedata.normalize("NFKC", text)
    text = _TASHKEEL.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = _ALEF_VARIANTS.sub("\u0627", text)
    text = text.replace("\u0649", "\u064A")  # ى -> ي
    if ta_marbuta:
        text = text.replace("\u0629", "\u0647")  # ة -> ه
    return text


def normalize_latin(text: str) -> str:
    """Normalisation légère pour le français et l'anglais.

    On applique NFKC (ligatures, espaces insécables...) et on réduit les
    espaces multiples. On garde les accents et la casse : le modèle e5
    les comprend et ils portent du sens en français.
    """
    text = unicodedata.normalize("NFKC", text)
    return _SPACES.sub(" ", text).strip()


def contains_arabic(text: str) -> bool:
    """Vrai si le texte contient au moins un caractère arabe."""
    return any("\u0600" <= ch <= "\u06FF" for ch in text)


def normalize_text(text: str, lang: str | None = None, arabic: bool = True) -> str:
    """Point d'entrée unique de la normalisation.

    - lang == "ar" (ou texte contenant de l'arabe si lang inconnue) :
      normalisation arabe si `arabic` est vrai ;
    - sinon : normalisation légère.
    Les espaces sont toujours compactés.
    """
    is_ar = lang == "ar" or (lang is None and contains_arabic(text))
    if is_ar and arabic:
        text = normalize_arabic(text)
    return normalize_latin(text)
