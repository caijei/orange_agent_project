"""
配置模块：读取环境变量，管理应用配置。
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """应用全局配置。"""

    # OpenAI / 兼容 API 配置
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "")
    OPENAI_MODEL_NAME: str = os.getenv("OPENAI_MODEL_NAME", "gpt-4o-mini")

    # 嵌入模型配置
    USE_LOCAL_EMBEDDINGS: bool = os.getenv("USE_LOCAL_EMBEDDINGS", "false").lower() == "true"
    LOCAL_EMBEDDING_MODEL: str = os.getenv(
        "LOCAL_EMBEDDING_MODEL", "shibing624/text2vec-base-chinese"
    )
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"

    # 应用配置
    APP_TITLE: str = os.getenv("APP_TITLE", "脐橙知识问答助手")
    MAX_HISTORY_TURNS: int = int(os.getenv("MAX_HISTORY_TURNS", "10"))

    # 知识库配置
    KNOWLEDGE_FILE: str = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "orange_knowledge.txt"
    )
    VECTOR_STORE_DIR: str = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "data", "vector_store"
    )

    # 检索配置
    RETRIEVAL_TOP_K: int = 4
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50


settings = Settings()
