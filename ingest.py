import os
import chromadb
import google.generativeai as genai

# 配置 Gemini

# 初始化 Chroma
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="docs")


def read_file(path):
    with open(path, "r") as f:
        return f.read()


def chunk_text(text, chunk_size=200):
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def embed(text):
    result = genai.embed_content(
        model="models/gemini-embedding-001",
        content=text
    )
    return result["embedding"]


def ingest():
    text = read_file("data/test.txt")
    chunks = chunk_text(text)

    print(f"Total chunks: {len(chunks)}")

    for i, chunk in enumerate(chunks):
        vector = embed(chunk)
        print(vector)
        collection.add(
            documents=[chunk],
            embeddings=[vector],
            ids=[f"chunk_{i}"]
        )

    print("✅ Ingestion complete!")


if __name__ == "__main__":
    ingest()