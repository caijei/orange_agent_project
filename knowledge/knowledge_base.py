"""
知识库模块：负责加载脐橙知识文档，构建/加载 FAISS 向量存储，提供相似度检索功能。
"""
from __future__ import annotations

import os
import logging
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config.settings import settings

logger = logging.getLogger(__name__)


def _build_embeddings():
    """根据配置返回嵌入模型实例。"""
    if settings.USE_LOCAL_EMBEDDINGS:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        logger.info("使用本地嵌入模型：%s", settings.LOCAL_EMBEDDING_MODEL)
        return HuggingFaceEmbeddings(
            model_name=settings.LOCAL_EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    else:
        from langchain_openai import OpenAIEmbeddings
        kwargs: dict = {
            "model": settings.OPENAI_EMBEDDING_MODEL,
            "api_key": settings.OPENAI_API_KEY,
        }
        if settings.OPENAI_BASE_URL:
            kwargs["base_url"] = settings.OPENAI_BASE_URL
        logger.info("使用 OpenAI 嵌入模型：%s", settings.OPENAI_EMBEDDING_MODEL)
        return OpenAIEmbeddings(**kwargs)


def _load_documents() -> List[Document]:
    """从知识文件加载并切分文档。"""
    if not os.path.exists(settings.KNOWLEDGE_FILE):
        raise FileNotFoundError(f"知识库文件不存在：{settings.KNOWLEDGE_FILE}")

    with open(settings.KNOWLEDGE_FILE, encoding="utf-8") as f:
        text = f.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    docs = splitter.create_documents([text])
    logger.info("文档切分完成，共 %d 个片段", len(docs))
    return docs


class KnowledgeBase:
    """脐橙知识向量库，单例模式，避免重复加载。"""

    _instance: "KnowledgeBase | None" = None

    def __init__(self, vector_store: FAISS, embeddings) -> None:
        self._vector_store = vector_store
        self._embeddings = embeddings

    @classmethod
    def get_instance(cls) -> "KnowledgeBase":
        """返回全局单例，首次调用时自动初始化。"""
        if cls._instance is None:
            cls._instance = cls._initialize()
        return cls._instance

    @classmethod
    def _initialize(cls) -> "KnowledgeBase":
        embeddings = _build_embeddings()
        store_dir = settings.VECTOR_STORE_DIR

        # 尝试从磁盘加载已有索引
        if os.path.exists(store_dir):
            try:
                logger.info("从磁盘加载 FAISS 向量索引：%s", store_dir)
                vector_store = FAISS.load_local(
                    store_dir, embeddings, allow_dangerous_deserialization=True
                )
                return cls(vector_store, embeddings)
            except Exception as exc:
                logger.warning("加载向量索引失败（%s），将重新构建", exc)

        # 从文档重新构建
        logger.info("首次构建 FAISS 向量索引...")
        docs = _load_documents()
        vector_store = FAISS.from_documents(docs, embeddings)

        # 持久化到磁盘
        os.makedirs(store_dir, exist_ok=True)
        vector_store.save_local(store_dir)
        logger.info("向量索引已保存至：%s", store_dir)

        return cls(vector_store, embeddings)

    def search(self, query: str, top_k: int | None = None) -> List[Document]:
        """执行相似度检索，返回最相关的文档片段。"""
        k = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
        return self._vector_store.similarity_search(query, k=k)

    def get_retriever(self, top_k: int | None = None):
        """返回 LangChain Retriever，可直接用于 RetrievalQA 等链。"""
        k = top_k if top_k is not None else settings.RETRIEVAL_TOP_K
        return self._vector_store.as_retriever(search_kwargs={"k": k})
