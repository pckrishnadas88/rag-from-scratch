
"""Tests for RAG prompt construction."""

from rag_app import build_prompt


def test_build_prompt_includes_context_and_question():
    """Verify that the prompt contains both context and question."""

    context = "Byte Bistro serves breakfast and lunch."
    question = "What meals does Byte Bistro serve?"

    prompt = build_prompt(question, context)

    assert context in prompt
    assert question in prompt
    assert "Answer the question using ONLY the context below." in prompt
    assert 'say "I don\'t know"' in prompt


def test_build_prompt_handles_empty_context():
    """Verify that an empty context does not cause an error."""

    prompt = build_prompt("Who founded Byte Bistro?", "")

    assert "Who founded Byte Bistro?" in prompt
    assert "Context:" in prompt
