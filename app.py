"""
脐橙知识问答助手 - Streamlit Web 应用入口
"""
import os
import sys

# 确保项目根目录在 Python 路径中
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
from config.settings import settings

# ──────────────────────────────────────────────────────────────────────────────
# 页面配置
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=settings.APP_TITLE,
    page_icon="🍊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# 自定义 CSS
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2rem;
        font-weight: bold;
        color: #E87722;
        text-align: center;
        padding: 1rem 0 0.5rem 0;
    }
    .subtitle {
        text-align: center;
        color: #888;
        margin-bottom: 1.5rem;
        font-size: 0.95rem;
    }
    .chat-user {
        background: #FFF3E0;
        border-left: 4px solid #E87722;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    .chat-assistant {
        background: #F1F8E9;
        border-left: 4px solid #4CAF50;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# 侧边栏
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/43/Oranges_and_orange_juice.jpg/320px-Oranges_and_orange_juice.jpg",
        caption="脐橙（Navel Orange）",
        use_container_width=True,
    )
    st.markdown("---")
    st.markdown("### ⚙️ 配置")

    api_key_input = st.text_input(
        "OpenAI API Key",
        value=settings.OPENAI_API_KEY,
        type="password",
        placeholder="sk-...",
        help="输入您的 OpenAI API Key，也可在 .env 文件中配置",
    )
    base_url_input = st.text_input(
        "API Base URL（可选）",
        value=settings.OPENAI_BASE_URL,
        placeholder="https://api.openai.com/v1",
        help="如使用第三方兼容 API（如 Azure、本地模型），请填写 Base URL",
    )
    model_input = st.selectbox(
        "模型",
        options=["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo", "gpt-4-turbo"],
        index=0,
        help="选择使用的 OpenAI 模型",
    )

    st.markdown("---")
    st.markdown("### 📖 使用说明")
    st.markdown(
        """
        本系统是基于 **LangChain ReAct Agent** 构建的
        **脐橙知识问答助手**，可回答：

        - 🍊 脐橙品种介绍
        - 🌿 种植与管理技术
        - 🐛 病虫害识别与防治
        - 💊 营养价值与食用建议
        - 📦 采收与贮藏方法
        - 📈 产业与市场信息

        **提示**：请输入具体问题，效果更佳。
        """
    )

    st.markdown("---")
    if st.button("🗑️ 清空对话历史", use_container_width=True):
        st.session_state.messages = []
        if "agent" in st.session_state:
            st.session_state.agent.reset_memory()
        st.success("对话历史已清空")


# ──────────────────────────────────────────────────────────────────────────────
# 主页面标题
# ──────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="main-title">🍊 脐橙知识问答助手</div>', unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">基于 Agent 技术的脐橙专业知识问答系统</div>',
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# 初始化 Session State
# ──────────────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent" not in st.session_state:
    st.session_state.agent = None


def _get_or_create_agent():
    """获取或创建 Agent 实例（延迟初始化）。"""
    current_key = api_key_input or settings.OPENAI_API_KEY
    current_url = base_url_input or settings.OPENAI_BASE_URL

    # 每次用户修改配置时重新创建
    config_sig = f"{current_key}|{current_url}|{model_input}"
    if (
        st.session_state.agent is None
        or st.session_state.get("_agent_config_sig") != config_sig
    ):
        if not current_key:
            return None, "⚠️ 请先在侧边栏中填写 OpenAI API Key"

        # 临时覆盖环境变量
        os.environ["OPENAI_API_KEY"] = current_key
        if current_url:
            os.environ["OPENAI_BASE_URL"] = current_url
        os.environ["OPENAI_MODEL_NAME"] = model_input

        # 重新加载配置
        settings.OPENAI_API_KEY = current_key
        settings.OPENAI_BASE_URL = current_url
        settings.OPENAI_MODEL_NAME = model_input

        from agents.orange_agent import OrangeAgent
        try:
            agent = OrangeAgent()
            st.session_state.agent = agent
            st.session_state._agent_config_sig = config_sig
        except Exception as e:
            return None, f"Agent 初始化失败：{e}"

    return st.session_state.agent, None


# ──────────────────────────────────────────────────────────────────────────────
# 显示历史对话
# ──────────────────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🙋" if msg["role"] == "user" else "🍊"):
        st.markdown(msg["content"])

# ──────────────────────────────────────────────────────────────────────────────
# 示例问题（首次进入时显示）
# ──────────────────────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("#### 💡 示例问题")
    example_questions = [
        "脐橙有哪些主要品种？各有什么特点？",
        "脐橙黄龙病如何识别和防治？",
        "纽荷尔脐橙什么时候成熟？如何判断成熟度？",
        "脐橙叶片发黄是什么原因？",
        "脐橙的施肥方法和时间安排是怎样的？",
        "赣南脐橙为什么这么有名？",
    ]
    cols = st.columns(2)
    for i, q in enumerate(example_questions):
        if cols[i % 2].button(q, key=f"example_{i}", use_container_width=True):
            st.session_state._pending_question = q
            st.rerun()

# ──────────────────────────────────────────────────────────────────────────────
# 处理示例问题的点击
# ──────────────────────────────────────────────────────────────────────────────
if "_pending_question" in st.session_state:
    pending_q = st.session_state.pop("_pending_question")
    st.session_state.messages.append({"role": "user", "content": pending_q})

    agent, err = _get_or_create_agent()
    if err:
        st.session_state.messages.append({"role": "assistant", "content": err})
    else:
        with st.spinner("🍊 正在查询脐橙知识库..."):
            answer = agent.ask(pending_q)
        st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()

# ──────────────────────────────────────────────────────────────────────────────
# 聊天输入框
# ──────────────────────────────────────────────────────────────────────────────
if prompt := st.chat_input("请输入您关于脐橙的问题…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🙋"):
        st.markdown(prompt)

    agent, err = _get_or_create_agent()
    with st.chat_message("assistant", avatar="🍊"):
        if err:
            st.warning(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
        else:
            with st.spinner("正在查询脐橙知识库..."):
                answer = agent.ask(prompt)
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
