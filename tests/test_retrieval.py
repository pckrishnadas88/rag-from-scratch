
"""Tests for semantic document retrieval."""

from unittest.mock import patch

import numpy as np

from rag_app import retrieve_relevant_chunks


def test_retrieve_relevant_chunks_returns_most_similar_first():
    """Verify that chunks are ranked by cosine similarity."""

    chunks = [
        "Information about annual leave.",
        "Popular menu items include avocado toast.",
        "Instructions for closing the restaurant.",
    ]

    # Each row represents the embedding of one document chunk.
    chunk_embeddings = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
        [-1.0, 0.0],
    ])

    # Simulate the embedding generated for the user's question.
    question_embedding = np.array([[0.9, 0.1]])

    with patch(
        "rag_app.generate_embeddings",
        return_value=question_embedding,
    ):
        results = retrieve_relevant_chunks(
            "What food is available?",
            chunks,
            chunk_embeddings,
            top_k=2,
        )

    assert results == [
        "Popular menu items include avocado toast.",
        "Information about annual leave.",
    ]


def test_retrieve_relevant_chunks_respects_top_k():
    """Verify that retrieval returns only the requested number of chunks."""

    chunks = [
        "First document.",
        "Second document.",
        "Third document.",
    ]

    chunk_embeddings = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ])

    question_embedding = np.array([[1.0, 0.0]])

    with patch(
        "rag_app.generate_embeddings",
        return_value=question_embedding,
    ):
        results = retrieve_relevant_chunks(
            "My question",
            chunks,
            chunk_embeddings,
            top_k=1,
        )

    assert len(results) == 1
    assert results[0] == "First document."
