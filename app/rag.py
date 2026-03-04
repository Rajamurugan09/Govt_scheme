from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from app.intent import classify_intent
import os

DEFAULT_MESSAGE = "Sorry, the requested information is not available in the provided government scheme documents."


def _load_db(intent: str, embeddings: OllamaEmbeddings):
    db_path = os.path.join("vectorstore", f"{intent}_db")
    if not os.path.exists(db_path):
        return None

    return FAISS.load_local(
        db_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def ask_agent(query: str):
    intent = classify_intent(query)

    if intent == "unknown":
        return {"answer": DEFAULT_MESSAGE, "citations": []}

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db = _load_db(intent, embeddings)

    if db is None:
        return {"answer": DEFAULT_MESSAGE, "citations": []}

    docs = db.similarity_search(query, k=6)

    if not docs:
        return {"answer": DEFAULT_MESSAGE, "citations": []}

    context_parts = []
    citations = []

    for d in docs:
        context_parts.append(d.page_content)
        citations.append({
            "source": os.path.basename(d.metadata.get("source", "")),
            "page": d.metadata.get("page"),
        })

    context = "\n---\n".join(context_parts)

    llm = ChatOllama(
        model="llama3.2",
        temperature=0.1,
    )

    prompt = f"""
You are a helpful assistant for government schemes. Use only the provided context. If the answer is missing, reply: {DEFAULT_MESSAGE}

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm.invoke(prompt)
    answer = (response.content or "").strip()

    if not answer or answer.strip().lower() == "not found":
        return {"answer": DEFAULT_MESSAGE, "citations": []}

    return {
        "answer": answer,
        "citations": citations,
    }
