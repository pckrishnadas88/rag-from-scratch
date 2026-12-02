
"""Tests for loading and splitting Markdown documents."""

from rag_app import load_document_chunks


def test_load_document_chunks_reads_multiple_files(tmp_path, monkeypatch):
    """Verify that paragraphs from multiple Markdown files are loaded."""

    # Create sample Markdown documents.
    (tmp_path / "employee-handbook.md").write_text(
        "Remote work policy.\n\nAnnual leave policy.",
        encoding="utf-8",
    )

    (tmp_path / "operations-guide.md").write_text(
        "Menu information.\n\nFood storage rules.",
        encoding="utf-8",
    )

    # Point the application to our temporary directory.
    monkeypatch.setattr("rag_app.DOCUMENTS_DIR", tmp_path)

    chunks = load_document_chunks()

    assert len(chunks) == 4
    assert "Remote work policy." in chunks
    assert "Annual leave policy." in chunks
    assert "Menu information." in chunks
    assert "Food storage rules." in chunks


def test_load_document_chunks_ignores_empty_paragraphs(tmp_path, monkeypatch):
    """Verify that blank paragraphs are ignored."""

    (tmp_path / "sample.md").write_text(
        "\n\n  First paragraph.  \n\n\n  Second paragraph.  ",
        encoding="utf-8",
    )

    monkeypatch.setattr("rag_app.DOCUMENTS_DIR", tmp_path)

    chunks = load_document_chunks()

    assert chunks == [
        "First paragraph.",
        "Second paragraph.",
    ]


def test_load_document_chunks_returns_empty_list(tmp_path, monkeypatch):
    """Verify that an empty directory returns an empty list."""

    monkeypatch.setattr("rag_app.DOCUMENTS_DIR", tmp_path)

    assert load_document_chunks() == []
