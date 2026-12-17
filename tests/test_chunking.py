"""Tests du découpage en chunks et des métadonnées."""
from src.ingestion.chunking import chunk_text, split_paragraphs, split_sentences
from src.ingestion.loader import chunk_id, content_hash, make_chunks, make_document

LONG_FR = "\n\n".join(
    " ".join(f"Phrase numéro {p}-{s} qui parle de Carthage et de son histoire." for s in range(8))
    for p in range(10))


def test_short_text_single_chunk():
    assert chunk_text("Un texte court.") == ["Un texte court."]


def test_chunks_respect_max_size():
    chunks = chunk_text(LONG_FR, size=800, overlap=150)
    assert len(chunks) > 3
    assert all(len(c) <= 800 for c in chunks)


def test_chunks_overlap():
    chunks = chunk_text(LONG_FR, size=800, overlap=150)
    # la dernière phrase d'un chunk réapparaît au début du suivant
    for a, b in zip(chunks, chunks[1:]):
        last_sentence = split_sentences(a.split("\n")[-1])[-1]
        assert last_sentence in b


def test_no_text_lost():
    chunks = chunk_text(LONG_FR, size=800, overlap=150)
    joined = " ".join(chunks)
    for sentence in split_sentences(LONG_FR.replace("\n\n", " ")):
        assert sentence in joined


def test_arabic_sentence_split():
    assert split_sentences("ما هذا؟ هذه مدينة. جميلة!") == ["ما هذا؟", "هذه مدينة.", "جميلة!"]


def test_wiki_headings_kept_as_text():
    assert split_paragraphs("Intro.\n\n== Histoire ==\nTexte.") == ["Intro.", "Histoire\nTexte."]


def test_very_long_sentence_is_hard_split():
    chunks = chunk_text("mot " * 600, size=800, overlap=150)
    assert all(len(c) <= 800 for c in chunks)


def test_chunk_metadata_and_deterministic_ids():
    doc = make_document("Texte.\n\n" + LONG_FR, lang="fr", title="Carthage",
                        source_url="https://fr.wikipedia.org/wiki/Carthage", topic_id="carthage")
    chunks = make_chunks(doc)
    expected = {"chunk_id", "doc_id", "topic_id", "lang", "title", "source_url", "position",
                "content_hash", "text", "text_norm"}
    assert expected <= set(chunks[0])
    assert chunks[0]["doc_id"] == "fr_carthage"
    assert [c["position"] for c in chunks] == list(range(len(chunks)))
    assert chunks[1]["chunk_id"] == chunk_id("fr_carthage", 1)


def test_content_hash_changes_with_content():
    assert content_hash("a") == content_hash("a")
    assert content_hash("a") != content_hash("b")
