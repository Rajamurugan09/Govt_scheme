from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
import os

BASE_DATA_PATH = "data"
BASE_VECTOR_PATH = "vectorstore"

def create_vector_db():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    for domain in os.listdir(BASE_DATA_PATH):
        domain_path = os.path.join(BASE_DATA_PATH, domain)

        if not os.path.isdir(domain_path):
            continue

        documents = []

        for file in os.listdir(domain_path):
            if file.endswith(".pdf"):
                loader = PyPDFLoader(os.path.join(domain_path, file))
                documents.extend(loader.load())

        if not documents:
            continue

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        db = FAISS.from_documents(chunks, embeddings)

        db_path = os.path.join(BASE_VECTOR_PATH, f"{domain}_db")
        db.save_local(db_path)

        print(f"✅ Vector DB created for: {domain}")

if __name__ == "__main__":
    create_vector_db()
