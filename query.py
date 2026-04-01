import os
import chromadb
import google.generativeai as genai

# 配置 Gemini
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# 初始化 Chroma（持久化）
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_collection(name="docs")


# ===== Embedding =====
def embed(text):
    result = genai.embed_content(
        model="models/gemini-embedding-001",
        content=text
    )
    return result["embedding"]


# ===== Query Vector DB =====
def retrieve(query, top_k=3):
    query_embedding = embed(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    print(results)
    return results["documents"][0]


# ===== Generate Answer =====
def generate_answer(query, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a helpful assistant.

Answer the question based ONLY on the context below.

Context:
{context}

Question:
{query}

Answer:
"""

    model = genai.GenerativeModel("models/gemini-2.5-flash")

    response = model.generate_content(prompt)

    return response.text


# ===== Main =====
if __name__ == "__main__":
    while True:
        query = input("\nAsk a question (type 'exit' to quit): ")

        if query.lower() == "exit":
            break

        chunks = retrieve(query)
        print("\n[Retrieved Context]")
        for c in chunks:
            print("-", c)

        answer = generate_answer(query, chunks)

        print("\n[Answer]")
        print(answer)