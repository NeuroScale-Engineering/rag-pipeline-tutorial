# RAG Pipeline from Scratch — Python, LangChain, Pinecone

Build a complete Retrieval-Augmented Generation (RAG) pipeline in 70 lines of Python. Load PDFs, chunk them, embed with HuggingFace, store in Pinecone, and query with Ollama — all free.

**Watch the full tutorial:** [NeuralScale on YouTube](https://youtube.com/watch?v=N8_xAzsmnKk)

## What This Does

```
You have 10 research papers (PDFs).
You ask: "What are the key findings about RAG?"
You get: A cited answer in under 3 seconds.
```

## Tech Stack (All Free)

| Component | Tool | Cost |
|-----------|------|------|
| PDF Loading | LangChain PyPDFLoader | Free |
| Chunking | RecursiveCharacterTextSplitter (512 tokens) | Free |
| Embeddings | HuggingFace all-MiniLM-L6-v2 (384 dims) | Free (local) |
| Vector DB | Pinecone Serverless (free tier: 100K vectors) | Free |
| LLM | Ollama llama3.1 (local) | Free |
| Orchestration | LangChain LCEL | Free |

## Quick Start

```bash
# 1. Clone
git clone https://github.com/NeuroScale-Engineering/rag-pipeline-tutorial.git
cd rag-pipeline-tutorial

# 2. Install dependencies
pip install -r requirements.txt

# 3. Install Ollama + pull model
# https://ollama.ai
ollama pull llama3.1

# 4. Get a free Pinecone API key
# https://www.pinecone.io (free tier)
cp .env.example .env
# Edit .env with your Pinecone API key

# 5. Add your PDFs
mkdir pdfs
# Drop PDF files into the pdfs/ folder

# 6. Run
python rag_pipeline.py

# Or with a specific query:
python rag_pipeline.py --query "What are vector databases?"

# Skip re-indexing (use existing Pinecone index):
python rag_pipeline.py --skip-index --query "your question"
```

## How It Works

```
PDFs → Chunk (512 tokens) → Embed (384-dim vectors) → Store in Pinecone
                                                            ↓
User Query → Embed → Similarity Search (Top-4) → LLM → Cited Answer
```

1. **Load** — PyPDFLoader reads every PDF in the `pdfs/` folder
2. **Chunk** — Split into ~512-token chunks with 50-token overlap
3. **Embed** — HuggingFace converts each chunk to a 384-dim vector (captures meaning, not keywords)
4. **Store** — All vectors go into Pinecone for fast similarity search
5. **Query** — Your question gets embedded, Pinecone finds the 4 most relevant chunks, LLM generates a grounded answer

## Project Structure

```
rag-pipeline-tutorial/
├── rag_pipeline.py    # The complete pipeline (run this)
├── requirements.txt   # Python dependencies
├── .env.example       # API key template
├── .env               # Your actual keys (git-ignored)
└── pdfs/              # Your PDF documents (git-ignored)
```

## License

MIT

---

Built by [NeuralScale](https://youtube.com/@neuralscale09)
