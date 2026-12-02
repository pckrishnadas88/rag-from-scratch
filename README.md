# RAG from Scratch – Build a Document Q&A Assistant with Ollama

A beginner-friendly Retrieval-Augmented Generation (RAG) application built using Python, Ollama, and NumPy.

This project demonstrates how to build a simple RAG pipeline from scratch, without relying on frameworks like LangChain or external vector databases.

The application, **BistroBot**, answers questions using information retrieved from multiple Markdown documents.

The goal is to understand the fundamental building blocks of RAG: document loading, chunking, embeddings, semantic search, context retrieval, and LLM response generation.

## Features

- Load multiple Markdown documents from the `docs/` directory.
- Split documents into smaller text chunks.
- Generate text embeddings using Ollama.
- Perform semantic search using cosine similarity.
- Retrieve the most relevant document chunks for a question.
- Build context-aware prompts for an LLM.
- Generate answers using a local Ollama model.
- Debug mode to inspect each stage of the RAG pipeline.
- Interactive command-line interface.

## What is RAG?

Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with Large Language Models (LLMs).

Instead of asking an LLM to answer a question using only its pretrained knowledge, RAG retrieves relevant information from external documents and provides that information as context.

A basic RAG application has two main stages:

1. **Indexing:** Documents are loaded, split into chunks, and converted into embeddings.
2. **Question Answering:** A question is embedded, relevant chunks are retrieved, and the LLM generates an answer using the retrieved context.

## How It Works

### 1. Document Indexing

```text
Markdown Documents
       |
       v
 Document Loading
       |
       v
  Text Chunking
       |
       v
 Embedding Generation
       |
       v
 Document Embeddings
```

The application reads all Markdown files from the `docs/` directory, splits their content into paragraphs, and generates embeddings for each chunk.

The embeddings are kept in memory while the application runs.

### 2. Question Answering

```text
     User Question
           |
           v
  Generate Question Embedding
           |
           v
   Cosine Similarity Search
           |
           v
   Retrieve Relevant Chunks
           |
           v
      Build Prompt
           |
           v
    Ollama Chat Model
           |
           v
     Generated Answer
```

When a user asks a question, the application:

1. Generates an embedding for the question.
2. Compares it with the stored document embeddings.
3. Retrieves the top three most relevant chunks.
4. Combines the retrieved chunks with the question.
5. Sends the resulting prompt to the Ollama chat model.
6. Displays the generated answer.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application logic |
| Ollama | Local embedding and chat model inference |
| NumPy | Vector operations and cosine similarity |
| Requests | Communication with Ollama API |
| nomic-embed-text | Text embedding model |
| qwen3:4b-instruct | Chat / generation model |

## Prerequisites

Install the following before running the project:

- Python 3.10 or later
- [Ollama](https://ollama.com/)
- [uv](https://docs.astral.sh/uv/) (Python package manager)

### Download the Ollama Models

Run the following commands:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

### Install Dependencies

```bash
uv add requests numpy
```

## Project Structure

```text
rag-from-scratch/
│
├── docs/
│   ├── employee-handbook.md
│   └── operations-guide.md
│
├── rag.py
├── debug.py
├── README.md
└── pyproject.toml
```

### Main Files

- `rag.py` – Contains the document loading, chunking, embedding generation, retrieval, prompt construction, and answer generation logic.
- `debug.py` – Contains debugging helpers for inspecting the RAG pipeline.
- `docs/` – Contains the Markdown documents used as the knowledge source.

## Running the Application

Start Ollama first, ensuring the required models are available.

Run the application:

```bash
uv run rag.py
```

You should see a welcome message:

```text
==================================================
          Welcome to BistroBot!
==================================================
I'm your Byte Bistro knowledge assistant.
I've loaded your knowledge documents.
Ask me anything about Byte Bistro.
Type 'exit' or 'quit' whenever you want to leave.
==================================================

You:
```

Ask questions interactively.

Type `exit` or `quit` to stop the application.

## Sample Questions

The project includes two sample knowledge documents:

- `employee-handbook.md`
- `operations-guide.md`

Try asking questions from different topics.

### Employee Handbook

- What is the company's remote work policy?
- How many days of annual leave are employees entitled to?
- What is the procedure for requesting leave?

### Operations Guide

- What food items are available at Byte Bistro?
- What should staff do if equipment stops working?
- Who is allowed to place supplier orders?
- What should the closing team do at the end of the day?

### Questions Across Multiple Documents

- What are the responsibilities of employees and shift supervisors?
- What procedures should staff follow when handling problems?

The application searches across chunks from all Markdown documents. Answers depend on the information available in those documents and the chunks retrieved.

## Understanding the Core RAG Concepts

This project implements the following concepts:

### 1. Document Loading and Chunking

Documents are loaded from the `docs/` directory and split into smaller text chunks.

Chunking makes it possible to retrieve relevant sections instead of passing entire documents to the LLM.

### 2. Embeddings

Embeddings represent text as numerical vectors.

The application uses Ollama's `nomic-embed-text` model to convert document chunks and user questions into vectors.

Similar text generally has embeddings that are closer together in vector space.

### 3. Semantic Search

The application uses cosine similarity to compare the question embedding with document embeddings.

This helps retrieve text based on semantic similarity rather than relying only on exact keyword matches.

### 4. Context Retrieval

The most relevant chunks are selected and combined into a context.

The current implementation retrieves the top three chunks.

### 5. Prompt Construction

The retrieved context and original question are combined into a prompt.

This gives the LLM relevant information to use when generating its response.

### 6. Answer Generation

The final prompt is sent to the Ollama chat model, which generates a natural-language response.

## Debug Mode – Visualizing the RAG Pipeline

The project includes a separate `debug.py` file to make the internal processing easier to understand.

Debug mode displays information from different stages of the pipeline:

1. Document loading and chunking.
2. Embedding generation.
3. User question.
4. Retrieved document chunks.
5. Final prompt sent to the LLM.
6. Generated LLM response.

### Enable or Disable Debug Mode

Open `debug.py`:

```python
DEBUG = True
DEBUG_DELAY = 1.5
```

Set `DEBUG` to `False` to disable debug output.

`DEBUG_DELAY` controls the delay between displayed debug sections.

This is intended for learning and inspecting the pipeline, not production logging.

## Learning Objectives

By exploring this project, you can understand:

- How a basic RAG pipeline works.
- How to load and process multiple documents.
- How text embeddings are generated.
- How cosine similarity is used for semantic retrieval.
- How relevant context is selected.
- How an LLM uses retrieved context to answer questions.
- How Python applications communicate with locally hosted LLMs.

## Current Limitations

This is an educational implementation designed to demonstrate the fundamentals of RAG.

Some current limitations include:

- Documents are limited to Markdown files.
- Chunking uses paragraph-based splitting.
- Embeddings are generated again whenever the application starts.
- Embeddings are stored in memory rather than persistent storage.
- Retrieval uses a fixed top-three selection.
- There is no similarity threshold or retrieval evaluation.
- There is no API, web interface, authentication, or multi-user support.
- There is no production monitoring or deployment setup.

These limitations are intentional for this first implementation. The focus is on understanding the underlying concepts before introducing additional frameworks and infrastructure.

## Possible Future Improvements

Some ideas for extending the project:

- Add configurable chunk sizes and overlapping chunks.
- Persist document embeddings between application runs.
- Store and display document source information.
- Display similarity scores for retrieved chunks.
- Add a configurable similarity threshold.
- Support PDF and other document formats.
- Evaluate retrieval quality and answer accuracy.
- Integrate a vector database such as ChromaDB or Qdrant.
- Expose the RAG pipeline through a FastAPI application.

## Credits and Learning Resources

This project was developed as a hands-on learning exercise to understand the fundamentals of Retrieval-Augmented Generation.

The following tutorial helped introduce the concepts:

[Tech With Tim – RAG Tutorial](https://www.youtube.com/watch?v=f9uAG3AQGWM)

The implementation in this repository is an independently developed learning project with its own code structure and additional debugging features.

## License

This repository is intended as an educational project. Check the licenses of any third-party dependencies and referenced materials before redistributing them.