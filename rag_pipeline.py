#!/usr/bin/env python3
"""
Complete RAG Pipeline — Build from Scratch
==========================================
This is the working code shown in NeuralScale Video 2.
Run: python rag_pipeline.py --query "your question"
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()

# ─── Step 1: Load PDFs ────────────────────────────────────
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

def load_documents(path="./pdfs"):
    loader = DirectoryLoader(
        path=path,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from {path}")
    return documents

# ─── Step 2: Chunk Documents ──────────────────────────────
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks

# ─── Step 3: Create Embeddings ────────────────────────────
from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embeddings():
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    # Quick test
    test = embeddings.embed_query("hello world")
    print(f"Embedding dimensions: {len(test)}")
    return embeddings

# ─── Step 4: Store in Pinecone ────────────────────────────
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

INDEX_NAME = "rag-demo"

def store_in_pinecone(chunks, embeddings):
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    # Create index if it doesn't exist
    if INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=INDEX_NAME,
            dimension=384,  # all-MiniLM-L6-v2 = 384 dims
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        print(f"Created index '{INDEX_NAME}'")

    vector_store = PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=INDEX_NAME
    )
    print(f"Stored {len(chunks)} vectors in Pinecone")
    return vector_store

def get_existing_store(embeddings):
    """Connect to existing Pinecone index (skip re-indexing)."""
    return PineconeVectorStore(
        index_name=INDEX_NAME,
        embedding=embeddings
    )

# ─── Step 5: Build RAG Chain ─────────────────────────────
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def build_rag_chain(vector_store):
    llm = ChatOllama(model="llama3.1")
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    template = """Answer the question based ONLY on the following context.
If the context doesn't contain the answer, say "I don't have enough information."

Context:
{context}

Question: {question}

Answer:"""

    prompt = ChatPromptTemplate.from_template(template)

    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain

# ─── Main ─────────────────────────────────────────────────
def main():
    query = "What are the key findings about retrieval augmented generation?"

    if "--query" in sys.argv:
        idx = sys.argv.index("--query")
        if idx + 1 < len(sys.argv):
            query = sys.argv[idx + 1]

    skip_index = "--skip-index" in sys.argv

    print("=" * 50)
    print("  RAG Pipeline — NeuralScale Demo")
    print("=" * 50)

    # Load and process
    embeddings = get_embeddings()

    if skip_index:
        print("Connecting to existing Pinecone index...")
        vector_store = get_existing_store(embeddings)
    else:
        documents = load_documents()
        chunks = chunk_documents(documents)
        vector_store = store_in_pinecone(chunks, embeddings)

    # Build chain and query
    print(f"\nQuery: {query}")
    print("Searching...\n")

    rag_chain = build_rag_chain(vector_store)
    result = rag_chain.invoke(query)

    print("Answer:")
    print(result)


if __name__ == "__main__":
    main()
