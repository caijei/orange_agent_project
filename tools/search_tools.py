"""
工具模块：定义供 Agent 调用的各种工具。
"""
from __future__ import annotations

import logging
from langchain_core.tools import Tool

logger = logging.getLogger(__name__)


def build_retrieval_tool():
    """构建脐橙知识检索工具（懒加载知识库，避免未配置 API KEY 时启动失败）。"""
    from knowledge.knowledge_base import KnowledgeBase

    def _search(query: str) -> str:
        """在脐橙知识库中检索与问题最相关的内容。"""
        try:
            kb = KnowledgeBase.get_instance()
            docs = kb.search(query)
            if not docs:
                return "未在知识库中找到相关信息。"
            results = []
            for i, doc in enumerate(docs, 1):
                results.append(f"[片段{i}]\n{doc.page_content}")
            return "\n\n".join(results)
        except Exception as exc:
            logger.error("知识库检索出错：%s", exc)
            return f"知识库检索时发生错误：{exc}"

    return Tool(
        name="orange_knowledge_search",
        func=_search,
        description=(
            "搜索脐橙知识库。当用户询问脐橙相关问题时，"
            "包括品种、营养价值、种植技术、病虫害防治、采收贮藏、产业等内容，"
            "应优先使用此工具获取准确信息。"
            "输入应为简洁的查询关键词或问句，如'脐橙施肥方法'或'黄龙病如何防治'。"
        ),
    )
