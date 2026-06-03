"""
BluaDiagnostics — Pipeline RAG
==============================
Chunking, embeddings (sentence-transformers) e vector store (Chroma)
sobre o Protocolo Manchester Adaptado Care Plus.
"""

import os
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURAÇÃO
# ──────────────────────────────────────────────────────────────────────────────

KNOWLEDGE_BASE_PATH = Path(__file__).parent.parent.parent / "data" / "knowledge_base"
CHROMA_PERSIST_DIR = Path(__file__).parent.parent.parent / "data" / "chroma_db"
COLLECTION_NAME = "blua_manchester_protocol"

# Modelo de embeddings leve, open-source (sem API key necessária)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings() -> HuggingFaceEmbeddings:
    """Retorna embeddings configurados."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_and_chunk_documents() -> list[Document]:
    """
    Carrega e realiza chunking do Protocolo Manchester.
    Estratégia: MarkdownHeaderTextSplitter para preservar contexto clínico,
    seguido de RecursiveCharacterTextSplitter para chunks menores.
    """
    docs = []
    kb_path = KNOWLEDGE_BASE_PATH / "manchester_protocol.md"

    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base não encontrada: {kb_path}")

    # Carrega o documento
    raw_text = kb_path.read_text(encoding="utf-8")

    # Splitter por headers Markdown (preserva estrutura clínica)
    headers_to_split_on = [
        ("#", "secao_principal"),
        ("##", "secao"),
        ("###", "subsecao"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,
    )
    header_docs = md_splitter.split_text(raw_text)

    # Splitter recursivo para garantir tamanho adequado dos chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", ",", " "],
    )

    for doc in header_docs:
        splits = text_splitter.split_documents([doc])
        # Adiciona metadados de fonte
        for split in splits:
            split.metadata["source"] = "manchester_protocol_careplus"
            split.metadata["version"] = "v2.0_sprint2"
        docs.extend(splits)

    return docs


def build_vector_store(force_rebuild: bool = False) -> Chroma:
    """
    Constrói ou carrega o vector store Chroma.

    Args:
        force_rebuild: Se True, reconstrói mesmo que já exista.
    """
    embeddings = get_embeddings()
    persist_dir = str(CHROMA_PERSIST_DIR)

    # Verifica se já existe
    if not force_rebuild and CHROMA_PERSIST_DIR.exists() and any(CHROMA_PERSIST_DIR.iterdir()):
        print(f"[RAG] Carregando vector store existente: {persist_dir}")
        return Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )

    # Constrói do zero
    print("[RAG] Construindo vector store...")
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)

    docs = load_and_chunk_documents()
    print(f"[RAG] {len(docs)} chunks gerados do knowledge base.")

    vector_store = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=persist_dir,
    )

    print(f"[RAG] Vector store construído com {vector_store._collection.count()} vetores.")
    return vector_store


def get_retriever(k: int = 4, force_rebuild: bool = False):
    """
    Retorna retriever configurado do vector store.

    Args:
        k: Número de documentos a recuperar por query.
        force_rebuild: Reconstrói o índice se True.
    """
    vector_store = build_vector_store(force_rebuild=force_rebuild)
    return vector_store.as_retriever(
        search_type="mmr",  # Maximal Marginal Relevance — reduz redundância
        search_kwargs={"k": k, "fetch_k": k * 3},
    )


def retrieve_clinical_context(query: str, k: int = 4) -> str:
    """
    Recupera contexto clínico relevante para uma query.

    Returns:
        String formatada com os documentos recuperados.
    """
    retriever = get_retriever(k=k)
    docs = retriever.invoke(query)

    if not docs:
        return "Nenhum contexto clínico específico recuperado para esta query."

    context_parts = []
    for i, doc in enumerate(docs, 1):
        section = doc.metadata.get("secao", doc.metadata.get("secao_principal", "Protocolo"))
        context_parts.append(f"[Trecho {i} — {section}]\n{doc.page_content}")

    return "\n\n---\n\n".join(context_parts)
