from ingestion.text_cleaner import clean_text, remove_repeated_lines


def test_clean_text_collapses_whitespace_and_drops_page_numbers():
    cleaned = clean_text("Hello   world\n\n\n42\nPage 3\nNext line")
    assert "Hello world" in cleaned
    assert "\n\n\n" not in cleaned
    assert "42" not in cleaned.splitlines()
    assert "Page 3" not in cleaned


def test_clean_text_dehyphenates():
    assert "infrastructure" in clean_text("infra-\nstructure is critical")


def test_remove_repeated_lines_drops_headers():
    pages = ["Acme Corp - Internal Document\nBody one", "Acme Corp - Internal Document\nBody two",
             "Acme Corp - Internal Document\nBody three"]
    out = remove_repeated_lines(pages)
    assert all("Acme Corp" not in p for p in out)
    assert "Body one" in out[0]


def test_remove_repeated_lines_works_for_two_page_docs():
    pages = ["Acme Corp - Internal Document\nBody one", "Acme Corp - Internal Document\nBody two"]
    out = remove_repeated_lines(pages)
    assert all("Acme Corp" not in p for p in out)
    assert "Body two" in out[1]
