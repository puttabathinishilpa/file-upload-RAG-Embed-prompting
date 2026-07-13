import os
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import get_embeddings_from_gcp

def ingest_file(
    file_path,
    persist_directory="./pdf_rag_vector_base",
    collection_name="pdf_rag_collection"
):
    """
    Dynamically ingest a single PDF file into Chroma vector store.
    """

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"{file_path} not found")

    # 1. Load PDF
    loader = PyMuPDFLoader(file_path)
    docs = loader.load()
    print(f"Loaded {len(docs)} pages from {file_path}")

    # 2. Attach metadata
    filename = os.path.basename(file_path)
    for doc in docs:
        doc.metadata["topic"] = filename.replace(".pdf", "")

    # 3. Split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # 4. Create embeddings
    embedding_function = get_embeddings_from_gcp()

    # 5. Store in Chroma
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function,
        collection_name=collection_name,
        persist_directory=persist_directory
    )

    print(f"Stored {vector_store._collection.count()} chunks in Chroma")
    return vector_store
