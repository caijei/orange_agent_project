"""
单元测试：知识库模块
"""
import os
import sys
import tempfile
import pytest

# 确保项目根目录在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# 设置测试环境变量（避免真实 API 调用）
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ["USE_LOCAL_EMBEDDINGS"] = "false"


# ──────────────────────────────────────────────────────────────────────────────
# 辅助函数：构建内存级 FAISS 向量存储（无需 API Key）
# ──────────────────────────────────────────────────────────────────────────────

def _build_fake_kb(docs_text: str):
    """
    用 FakeEmbeddings 构建一个轻量级 FAISS 知识库，不调用真实 API。
    """
    from langchain_community.embeddings import FakeEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
    from knowledge.knowledge_base import KnowledgeBase

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200, chunk_overlap=20,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    docs = splitter.create_documents([docs_text])
    embeddings = FakeEmbeddings(size=128)
    vector_store = FAISS.from_documents(docs, embeddings)

    # 注入 KnowledgeBase 单例，绕过真实 API
    KnowledgeBase._instance = KnowledgeBase(vector_store, embeddings)
    return KnowledgeBase._instance


# ──────────────────────────────────────────────────────────────────────────────
# fixtures
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def reset_kb_singleton():
    """每个测试前后重置 KnowledgeBase 单例。"""
    from knowledge.knowledge_base import KnowledgeBase
    KnowledgeBase._instance = None
    yield
    KnowledgeBase._instance = None


@pytest.fixture
def sample_text():
    return (
        "脐橙含有丰富的维生素C，每100克含33-60毫克维生素C。\n\n"
        "黄龙病是脐橙最严重的病害，由韧皮部杆菌引起，通过柑橘木虱传播。\n\n"
        "纽荷尔脐橙是中国种植最广泛的品种，11月至12月成熟。\n\n"
        "赣南脐橙产区位于江西省赣州市，年产量超过100万吨。\n\n"
        "脐橙施肥分为萌芽肥、谢花肥、壮果肥和采后肥四个阶段。"
    )


# ──────────────────────────────────────────────────────────────────────────────
# 知识库测试
# ──────────────────────────────────────────────────────────────────────────────

class TestKnowledgeBase:
    def test_search_returns_results(self, sample_text):
        """search() 应返回非空结果列表。"""
        kb = _build_fake_kb(sample_text)
        results = kb.search("维生素C", top_k=2)
        assert isinstance(results, list)
        assert len(results) > 0

    def test_search_returns_documents(self, sample_text):
        """search() 返回的每个元素应为 Document 对象，包含 page_content。"""
        from langchain_core.documents import Document
        kb = _build_fake_kb(sample_text)
        results = kb.search("黄龙病", top_k=2)
        for doc in results:
            assert isinstance(doc, Document)
            assert isinstance(doc.page_content, str)
            assert len(doc.page_content) > 0

    def test_search_top_k(self, sample_text):
        """top_k 参数应控制返回结果数量上限。"""
        kb = _build_fake_kb(sample_text)
        results = kb.search("脐橙", top_k=2)
        assert len(results) <= 2

    def test_get_retriever(self, sample_text):
        """get_retriever() 应返回可调用的 retriever。"""
        kb = _build_fake_kb(sample_text)
        retriever = kb.get_retriever(top_k=2)
        assert retriever is not None
        docs = retriever.invoke("赣南脐橙")
        assert isinstance(docs, list)

    def test_singleton_pattern(self, sample_text):
        """KnowledgeBase.get_instance() 多次调用应返回同一实例。"""
        kb1 = _build_fake_kb(sample_text)
        from knowledge.knowledge_base import KnowledgeBase
        kb2 = KnowledgeBase.get_instance()
        assert kb1 is kb2


# ──────────────────────────────────────────────────────────────────────────────
# 工具测试
# ──────────────────────────────────────────────────────────────────────────────

class TestSearchTool:
    def test_tool_name(self):
        """工具名称应为 orange_knowledge_search。"""
        from tools.search_tools import build_retrieval_tool
        tool = build_retrieval_tool()
        assert tool.name == "orange_knowledge_search"

    def test_tool_description_not_empty(self):
        """工具描述不应为空。"""
        from tools.search_tools import build_retrieval_tool
        tool = build_retrieval_tool()
        assert len(tool.description) > 10

    def test_tool_search_with_kb(self, sample_text):
        """工具 func 调用应返回字符串结果。"""
        from tools.search_tools import build_retrieval_tool
        _build_fake_kb(sample_text)
        tool = build_retrieval_tool()
        result = tool.func("脐橙病害")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_tool_no_kb_returns_error_string(self):
        """知识库未初始化时，工具应返回错误信息字符串而非抛出异常。"""
        # 重置单例，让 KnowledgeBase.get_instance() 触发真实初始化（会失败）
        from knowledge.knowledge_base import KnowledgeBase
        KnowledgeBase._instance = None

        from tools.search_tools import build_retrieval_tool
        tool = build_retrieval_tool()

        # 此处会尝试真实初始化（无 API key），应捕获异常并返回错误字符串
        result = tool.func("脐橙")
        assert isinstance(result, str)


# ──────────────────────────────────────────────────────────────────────────────
# 配置测试
# ──────────────────────────────────────────────────────────────────────────────

class TestSettings:
    def test_default_model(self):
        """默认模型名称应已设置。"""
        from config.settings import settings
        assert settings.OPENAI_MODEL_NAME != ""

    def test_chunk_size_positive(self):
        """文本切片大小应为正整数。"""
        from config.settings import settings
        assert settings.CHUNK_SIZE > 0
        assert settings.CHUNK_OVERLAP >= 0

    def test_retrieval_top_k_positive(self):
        """检索结果数量应为正整数。"""
        from config.settings import settings
        assert settings.RETRIEVAL_TOP_K > 0

    def test_knowledge_file_path_exists(self):
        """知识库文件路径应存在。"""
        from config.settings import settings
        assert os.path.exists(settings.KNOWLEDGE_FILE), (
            f"知识库文件不存在：{settings.KNOWLEDGE_FILE}"
        )
