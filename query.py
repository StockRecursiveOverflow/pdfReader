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

# Use LLM to generate multiple queries for better recall, then aggregate results from vector DB
def retrieve_multi(query, top_k=3):
    # rewriten_query = rewrite_query(query)
    queries = generate_queries(query)

    all_docs = []

    for q in queries:
        emb = embed(q)
        results = collection.query(
            query_embeddings=[emb],
            n_results=top_k
        )
        all_docs.extend(results["documents"][0])

    # print("Aggregated docs: " + str(all_docs))
    return list(set(all_docs))

def rerank(query, docs):
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    scored = []

    for doc in docs:
        prompt = f"""
        You are a helpful AI assistant.

        Rate the relevance of the document to the query from 1 to 10.

        Query:
        {query}

        Document:
        {doc}

        Score:
        """
        response = model.generate_content(prompt)
        print(f"Reranking doc: {doc[:30]}... Score: {response.text.strip()}")
        try:
            score = float(response.text.strip())
        except:
            score = 0
        scored.append((doc, score))
    
    scored.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored[:3]]

# ===== Generate Answer =====
def generate_answer(query, context_chunks):
    context = "\n\n".join(context_chunks)

    prompt = f"""
    You are a helpful AI assistant.

    Use ONLY the provided context to answer the question.

    If the answer is not in the context, say:
    "I don't know based on the provided information."

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

    model = genai.GenerativeModel("models/gemini-2.5-flash")

    response = model.generate_content(prompt)

    return response.text

# use LLM to perform query rewrite
def rewrite_query(query):
    model = genai.GenerativeModel("models/gemini-2.5-flash")

    prompt = f"""
        Rewrite the user query to improve semantic search recall.
        Be concise and include relevant keywords.

        Original query:
        {query}

        Rewritten query:
    """

    response = model.generate_content(prompt)
    return response.text.strip()

# Use LLM to generate 3 queries for retrieval
def generate_queries(query):
    model = genai.GenerativeModel("models/gemini-2.5-flash")
    
    prompt = f"""
        Generate 3 different variations of the query to improve retrieval.
        Be concise and include relevant keywords.

        Origianl query:
        {query}

        Variations:
    """
    response = model.generate_content(prompt)
    queries = response.text.strip().split("\n")
    print("Multi query retrieval " + str(queries))
    return [q.strip("- ") for q in queries if q]

# ===== Main =====
if __name__ == "__main__":
    while True:
        query = input("\nAsk a question (type 'exit' to quit): ")

        if query.lower() == "exit":
            break

        docs = retrieve_multi(query, top_k=3)
        docs = rerank(query, docs)

        answer = generate_answer(query, docs)

        print("\n[Answer]")
        print(answer)