# ORIGINAL CODE IN THE VIDEO IS THIS COMMENTED CODE
# import requests
# import numpy as np
# from pathlib import Path

# OLLAMA = "http://localhost:11434"
# EMBED_MODEL = "nomic-embed-text"
# CHAT_MODEL = "qwen3:4b-instruct"


# def embed(texts):
#     r = requests.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
#     return np.array(r.json()["embeddings"])


# def ask_llm(prompt):
#     r = requests.post(f"{OLLAMA}/api/chat", json={
#         "model": CHAT_MODEL, "stream": False,
#         "messages": [{"role": "user", "content": prompt}],
#     })
#     return r.json()["message"]["content"]


# chunks = []
# for file in Path("docs").glob("*.md"):
#     chunks += [p.strip() for p in file.read_text(encoding="utf-8").split("\n\n") if p.strip()]
    

# chunk_vectors = embed(chunks)
# print(f"Indexed {len(chunks)} chunks\n")


# def retrieve(question, k=3):
#     q = embed([question])[0]
#     scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
#     return [chunks[i] for i in np.argsort(scores)[::-1][:k]]


# while True:
#     question = input("Ask: ")
#     context = "\n\n".join(retrieve(question))
#     prompt = f"""Answer the question using ONLY the context below.
# If the answer isn't in the context, say "I don't know".

# Context:
# {context}

# Question: {question}"""
#     print("\n" + ask_llm(prompt) + "\n")



import requests
import numpy as np

from pathlib import Path

from debug import debug_pipeline

# --------------------------------------------------
# Configuration
# --------------------------------------------------

OLLAMA_URL = "http://localhost:11434"

EMBEDDING_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

DOCUMENTS_DIR = Path("docs")
TOP_K = 3


# --------------------------------------------------
# 1. Generate embeddings
# --------------------------------------------------

def generate_embeddings(texts: list[str]) -> np.ndarray:
    """
    Convert a list of text strings into numerical vectors
    using Ollama's embedding model.

    Args:
        texts: A list of text strings to convert into embeddings.

    Example:
        Input:
            texts = [
                "Byte Bistro was founded in 2021.",
                "Employees receive one free drink per shift."
            ]

        Output:
            A NumPy array containing one embedding vector per text.

            Shape:
                (2, 768)

            Example (simplified):
                array([
                    [0.12, -0.34, 0.56, ...],
                    [0.21,  0.45, -0.18, ...]
                ])

            Note:
                Actual embedding vectors contain 768 dimensions
                for the configured nomic-embed-text model.

    Returns:
        np.ndarray: Numerical embedding vectors for the input texts.
    """

    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": texts,
        },
        timeout=120,
    )

    response.raise_for_status()

    embeddings = response.json()["embeddings"]

    return np.array(embeddings)


# --------------------------------------------------
# 2. Load documents and split them into chunks
# --------------------------------------------------

def load_document_chunks() -> list[str]:
    """
    Read Markdown files from the docs directory.

    Split each document into paragraphs.
    Each paragraph becomes an individual chunk.

     Example:

        docs/
        ├── employee-handbook.md
        └── operations-guide.md

        employee-handbook.md:
            Byte Bistro was founded in 2021.

            Employees receive one free drink per shift.

        operations-guide.md:
            Byte Bistro serves breakfast and lunch.

            Oat milk and soy milk are available.

        Output:
            [
                "Byte Bistro was founded in 2021.",
                "Employees receive one free drink per shift.",
                "Byte Bistro serves breakfast and lunch.",
                "Oat milk and soy milk are available."
            ]

    Returns:
        list[str]: A list containing all text chunks
        extracted from the Markdown documents.

    """

    chunks = []

    for file_path in DOCUMENTS_DIR.glob("*.md"):

        document = file_path.read_text(encoding="utf-8")

        paragraphs = document.split("\n\n")

        for paragraph in paragraphs:
            chunk = paragraph.strip()

            if chunk:
                chunks.append(chunk)

    return chunks


# --------------------------------------------------
# 3. Generate an answer using the LLM
# --------------------------------------------------

def generate_answer(prompt: str) -> str:
    """
    Send a prompt to Ollama's chat model
    and return its response.

    Args:
        prompt: The complete prompt containing the user's question
                and the relevant document context retrieved by RAG.

    Example:

        Input:
            prompt = '''
            Answer the question using only the context below.

            Context:
            Byte Bistro was founded in 2021.

            Question:
            When was Byte Bistro founded?
            '''

        Output:
            "Byte Bistro was founded in 2021."

        Another example:

        Input:
            prompt = '''
            Context:
            Byte Bistro serves breakfast and lunch.

            Question:
            How many employees work at Byte Bistro?
            '''

        Output:
            "I don't know"

    Returns:
        str: The response generated by the Ollama chat model.

    """

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        },
        timeout=120,
    )

    response.raise_for_status()

    return response.json()["message"]["content"]


# --------------------------------------------------
# 4. Retrieve relevant document chunks
# --------------------------------------------------

def retrieve_relevant_chunks(
    question: str,
    chunks: list[str],
    chunk_embeddings: np.ndarray,
    top_k: int = TOP_K,
) -> list[str]:
    """
    Find the most relevant document chunks
    using cosine similarity.

    Args:
        question: The user's question that needs to be answered.

        chunks: A list of text chunks extracted from all loaded
                Markdown documents.

        chunk_embeddings: NumPy array containing the embedding
                          vector for each document chunk.

        top_k: Number of most relevant chunks to retrieve.
               Defaults to TOP_K (3).

    Example:

        Input:
            question = "What food items are available?"

            chunks = [
                "Byte Bistro was founded in 2021.",
                "Employees receive one free drink per shift.",
                "Popular menu items include avocado toast and
                 chicken pesto panini.",
                "Oat milk and soy milk are available."
            ]

            top_k = 2

        Output:
            [
                "Popular menu items include avocado toast and
                 chicken pesto panini.",
                "Oat milk and soy milk are available."
            ]

        How it works:
            1. Convert the user's question into an embedding.
            2. Compare the question embedding with all chunk
               embeddings using cosine similarity.
            3. Rank chunks by similarity score.
            4. Return the top_k most relevant chunks.

    Returns:
        list[str]: The most relevant document chunks,
                   ordered by similarity.
    """

    # Convert the question into an embedding.
    question_embedding = generate_embeddings([question])[0]

    # Calculate cosine similarity between the question
    # and every document chunk.
    similarity_scores = (
        chunk_embeddings @ question_embedding
        / (
            np.linalg.norm(chunk_embeddings, axis=1)
            * np.linalg.norm(question_embedding)
        )
    )

    # Get the indices of the highest-scoring chunks.
    best_indices = np.argsort(similarity_scores)[::-1][:top_k]

    return [chunks[index] for index in best_indices]


# --------------------------------------------------
# 5. Build the RAG prompt
# --------------------------------------------------

def build_prompt(question: str, context: str) -> str:
    """
    Combine retrieved document chunks with the question.

    Combine retrieved document chunks with the user's question
    to create a prompt for the LLM.

    Args:
        question: The original question asked by the user.

        context: Relevant document chunks retrieved using
                 similarity search. These chunks are combined
                 into a single string.

    Example:

        Input:
            question = "What food items are available?"

            context = '''
            Popular menu items include avocado toast,
            tomato soup, and chicken pesto panini.

            Oat milk and soy milk are available as alternatives
            to dairy milk.
            '''

        Output:
            '''
            Answer the question using only the context below.
            If the answer is not available in the context,
            respond with "I don't know".

            Context:
            Popular menu items include avocado toast,
            tomato soup, and chicken pesto panini.

            Oat milk and soy milk are available as alternatives
            to dairy milk.

            Question:
            What food items are available?
            '''

    Returns:
        str: A formatted prompt containing the retrieved context
             and the user's question, ready for the chat model.
    """

    return f"""
Answer the question using ONLY the context below.

If the answer isn't in the context, say "I don't know".

Context:
{context}

Question:
{question}
"""


# --------------------------------------------------
# 6. Main application
# --------------------------------------------------

# def main():

#     # Load document chunks.
#     chunks = load_document_chunks()

#     if not chunks:
#         print("No documents found in the docs directory.")
#         return

#     # Generate embeddings once when the application starts.
#     chunk_embeddings = generate_embeddings(chunks)

#     print(f"Indexed {len(chunks)} document chunks.")
#     print("Ask questions about your documents.")
#     print("Type 'exit' to quit.\n")

#     while True:

#         question = input("Ask: ").strip()

#         if question.lower() in ("exit", "quit"):
#             break

#         if not question:
#             continue

#         # Find relevant document chunks.
#         relevant_chunks = retrieve_relevant_chunks(
#             question,
#             chunks,
#             chunk_embeddings,
#         )

#         # Combine retrieved chunks into context.
#         context = "\n\n".join(relevant_chunks)

#         # Build the final prompt.
#         prompt = build_prompt(question, context)

#         # Generate and display the answer.
#         answer = generate_answer(prompt)

#         print(f"\nAnswer:\n{answer}\n")


# if __name__ == "__main__":
#     main()

def main():

    # Load document chunks from all Markdown files.
    chunks = load_document_chunks()

    if not chunks:
        print("No documents found in the docs directory.")
        return

    # Generate embeddings once when the application starts.
    chunk_embeddings = generate_embeddings(chunks)

    # Display initial pipeline debugging information.
    debug_pipeline(
        chunks=chunks,
        embeddings=chunk_embeddings,
    )

    # Welcome message.
    print("\n" + "=" * 50)
    print("          Welcome to BistroBot!")
    print("=" * 50)
    print("I'm your Byte Bistro knowledge assistant.")
    print(f"I've loaded {len(chunks)} knowledge chunks.")
    print("Ask me anything about Byte Bistro.")
    print("Type 'exit' or 'quit' whenever you want to leave.")
    print("=" * 50 + "\n")

    # Keep accepting questions until the user exits.
    while True:

        question = input("You: ").strip()

        if question.lower() in ("exit", "quit"):
            print("\nBistroBot: Goodbye! Have a great day!\n")
            break

        if not question:
            continue

        # Find relevant document chunks.
        relevant_chunks = retrieve_relevant_chunks(
            question,
            chunks,
            chunk_embeddings,
        )

        # Combine retrieved chunks into context.
        context = "\n\n".join(relevant_chunks)

        # Build the final prompt.
        prompt = build_prompt(question, context)

        # Generate an answer using the LLM.
        answer = generate_answer(prompt)

        # Display debugging information for this question.
        debug_pipeline(
            question=question,
            retrieved_chunks=relevant_chunks,
            prompt=prompt,
            answer=answer,
        )

        # Display the final answer.
        print(f"\nBistroBot: {answer}\n")


if __name__ == "__main__":
    main()
