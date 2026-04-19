"""
Agent 模块：基于 LangGraph ReAct Agent 构建脐橙知识问答智能体。
"""
from __future__ import annotations

import logging
from typing import List, Dict

from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config.settings import settings
from tools.search_tools import build_retrieval_tool

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# 系统提示词
# ──────────────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "你是一位专业的脐橙知识顾问，熟悉脐橙的品种、营养价值、种植技术、"
    "病虫害防治、采收贮藏及产业信息。你的任务是帮助用户解答关于脐橙的各种问题。\n\n"
    "回答时请使用中文，语言友好、专业，条理清晰。"
    "当用户询问脐橙相关知识时，请优先使用 orange_knowledge_search 工具检索知识库，"
    "确保回答准确。"
)


def build_llm() -> ChatOpenAI:
    """根据配置构建 LLM 实例。"""
    kwargs: dict = {
        "model": settings.OPENAI_MODEL_NAME,
        "api_key": settings.OPENAI_API_KEY,
        "temperature": 0.3,
    }
    if settings.OPENAI_BASE_URL:
        kwargs["base_url"] = settings.OPENAI_BASE_URL
    return ChatOpenAI(**kwargs)


class OrangeAgent:
    """脐橙知识问答 Agent，封装 LangGraph ReAct Agent 及对话记忆。"""

    def __init__(self) -> None:
        self._tools = [build_retrieval_tool()]
        self._llm = build_llm()
        self._graph = create_react_agent(
            self._llm,
            tools=self._tools,
            prompt=SYSTEM_PROMPT,
        )
        # 手动维护对话历史（消息列表）
        self._history: List = []

    def ask(self, question: str) -> str:
        """
        向 Agent 提问，返回回答文本。

        Args:
            question: 用户的自然语言问题。

        Returns:
            Agent 生成的回答字符串。
        """
        try:
            # 构建输入消息（含历史上下文）
            messages = list(self._history) + [HumanMessage(content=question)]

            # 保留最近 N 轮（避免 token 超限）
            max_msgs = settings.MAX_HISTORY_TURNS * 2
            if len(messages) > max_msgs:
                messages = messages[-max_msgs:]

            result = self._graph.invoke({"messages": messages})

            # 提取最后一条 AIMessage 作为回答
            answer = ""
            for msg in reversed(result["messages"]):
                if isinstance(msg, AIMessage):
                    answer = msg.content
                    break

            if not answer:
                answer = "抱歉，我暂时无法回答这个问题。"

            # 更新历史记录
            self._history.append(HumanMessage(content=question))
            self._history.append(AIMessage(content=answer))

            return answer
        except Exception as exc:
            logger.error("Agent 执行出错：%s", exc)
            return f"处理问题时发生错误，请稍后重试。（详情：{exc}）"

    def reset_memory(self) -> None:
        """清除对话历史记录。"""
        self._history.clear()

    def get_history(self) -> List[Dict[str, str]]:
        """返回对话历史，格式为 [{'role': ..., 'content': ...}]。"""
        result = []
        for msg in self._history:
            if isinstance(msg, HumanMessage):
                result.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                result.append({"role": "assistant", "content": msg.content})
        return result
