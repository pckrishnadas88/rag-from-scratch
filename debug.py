
"""
debug.py

Simple console debugging utilities for the RAG application.

Set DEBUG to True to display pipeline information.
Set DEBUG to False to disable debug output.
"""
import time

DEBUG = False

DEBUG_DELAY = 1.5  # Seconds


def debug_print(title: str, content):
    """
    Print debug information and pause before the next stage.
    """
    if not DEBUG:
        return

    print(f"\n{'=' * 60}")
    print(f"DEBUG: {title}")
    print(f"{'=' * 60}")
    print(content)

    time.sleep(DEBUG_DELAY)


def debug_pipeline(
    chunks=None,
    embeddings=None,
    question=None,
    retrieved_chunks=None,
    prompt=None,
    answer=None,
):
    """
    Display the complete RAG pipeline execution in the console.

    All arguments are optional. Only supplied values are displayed.
    """

    if not DEBUG:
        return

    if chunks is not None:
        debug_print("DOCUMENT LOADING AND CHUNKING", 
                    f"Total chunks: {len(chunks)}\n{chunks}")

    if embeddings is not None:
        debug_print("EMBEDDING GENERATION",
                    f"Embedding shape: {embeddings.shape}")

    if question is not None:
        debug_print("USER QUESTION", question)

    if retrieved_chunks is not None:
        debug_print("RETRIEVED CHUNKS", retrieved_chunks)

    if prompt is not None:
        debug_print("FINAL PROMPT SENT TO LLM", prompt)

    if answer is not None:
        debug_print("LLM RESPONSE", answer)
