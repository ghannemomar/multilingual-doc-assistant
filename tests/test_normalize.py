"""Tests de la normalisation arabe et latine."""
from src.ingestion.normalize import contains_arabic, normalize_arabic, normalize_latin, normalize_text


def test_tashkeel_removed():
    # « مَدْرَسَةٌ » (avec voyelles) -> sans voyelles, ة -> ه
    assert normalize_arabic("مَدْرَسَةٌ") == "مدرسه"


def test_tatweel_removed():
    assert normalize_arabic("جمـــيل") == "جميل"


def test_alef_variants_unified():
    assert normalize_arabic("أحمد إسلام آمال ٱلله") == "احمد اسلام امال الله"


def test_alef_maqsura_to_ya():
    assert normalize_arabic("على") == "علي"


def test_ta_marbuta_optional():
    assert normalize_arabic("مدينة", ta_marbuta=False) == "مدينة"
    assert normalize_arabic("مدينة") == "مدينه"


def test_nfkc_presentation_forms():
    # Forme de présentation (ligature lam-alef isolée) -> lettres de base
    assert normalize_arabic("\uFEFB") == "لا"


def test_latin_light_normalization_keeps_accents():
    assert normalize_latin("Médina  de\u00a0Tunis ") == "Médina de Tunis"


def test_normalize_text_routes_by_language():
    assert normalize_text("أَهْلاً", "ar") == "اهلا"
    assert normalize_text("أَهْلاً", "ar", arabic=False) == "أَهْلاً"
    assert normalize_text("Café", "fr") == "Café"


def test_normalize_text_autodetects_arabic():
    assert normalize_text("إِلى") == "الي"


def test_contains_arabic():
    assert contains_arabic("Carthage قرطاج")
    assert not contains_arabic("Carthage")
