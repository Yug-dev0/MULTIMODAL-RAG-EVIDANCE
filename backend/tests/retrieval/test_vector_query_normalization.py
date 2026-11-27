from app.retrieval.vector_search import normalize_query_text


def test_normalize_query_text_whitespace():
    assert normalize_query_text("  what is   redis?  ") == "what is redis?"
    assert normalize_query_text("") == ""
    assert normalize_query_text("cache\n\tconsistency") == "cache consistency"


def test_normalize_query_text_unicode():
    # NFKC normalizes full-width characters and ligatures
    assert normalize_query_text("Memcached　Architecture") == "Memcached Architecture"
