
"""Tests for Ollama embedding generation."""

from unittest.mock import Mock, patch

import numpy as np

from rag_app import (
    EMBEDDING_MODEL,
    OLLAMA_URL,
    generate_embeddings,
)


def test_generate_embeddings_returns_numpy_array():
    """Verify that Ollama embeddings are converted into a NumPy array."""

    mock_response = Mock()
    mock_response.json.return_value = {
        "embeddings": [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    }

    with patch("rag_app.requests.post", return_value=mock_response) as mock_post:
        result = generate_embeddings(["First document", "Second document"])

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 3)

    np.testing.assert_allclose(
        result,
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
    )

    mock_post.assert_called_once_with(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": ["First document", "Second document"],
        },
        timeout=120,
    )

    mock_response.raise_for_status.assert_called_once()


def test_generate_embeddings_propagates_http_errors():
    """Verify that HTTP errors are not silently ignored."""

    mock_response = Mock()
    mock_response.raise_for_status.side_effect = RuntimeError(
        "Ollama unavailable"
    )

    with patch("rag_app.requests.post", return_value=mock_response):
        try:
            generate_embeddings(["Some text"])
        except RuntimeError as error:
            assert str(error) == "Ollama unavailable"
        else:
            raise AssertionError("Expected an HTTP error")
