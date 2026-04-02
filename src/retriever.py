import os
import logging

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import PDF_PATH, INDEX_DIR

logger = logging.getLogger(__name__)

_embeddings = OpenAIEmbeddings(model="text-embedding-3-large")


def _build_and_save() -> FAISS:
    """Load PDF, chunk, embed, save index to disk and return vector store."""
    logger.info("Building FAISS index from PDF …")
    docs = PyPDFLoader(PDF_PATH).load()

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=900, chunk_overlap=150
    ).split_documents(docs)

    for d in chunks:
        d.page_content = (
            d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
        )

    vs = FAISS.from_documents(chunks, _embeddings)
    os.makedirs(INDEX_DIR, exist_ok=True)
    vs.save_local(INDEX_DIR)
    logger.info("FAISS index saved to %s", INDEX_DIR)
    return vs


def build_retriever():
    """Return a retriever, loading the saved index if it exists."""
    if os.path.exists(os.path.join(INDEX_DIR, "index.faiss")):
        logger.info("Loading FAISS index from disk …")
        vs = FAISS.load_local(
            INDEX_DIR,
            _embeddings,
            allow_dangerous_deserialization=True,
        )
    else:
        vs = _build_and_save()

    return vs.as_retriever(search_type="similarity", search_kwargs={"k": 4})
