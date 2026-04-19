# 🍊 脐橙知识问答系统（Orange Agent Project）

本科毕设 · 基于 Agent 的脐橙知识问答

## 项目简介

本项目构建了一个基于 **LangGraph ReAct Agent** 的脐橙（Navel Orange）专业知识问答系统。系统通过检索增强生成（RAG）技术，从结构化的脐橙知识库中检索相关信息，并由大语言模型（LLM）生成友好、专业的回答。

### 主要功能

- 🍊 **品种介绍**：纽荷尔、赣南早、朋娜、华盛顿等脐橙品种
- 🌱 **种植技术**：建园选地、施肥、灌水、整形修剪等
- 🐛 **病虫害防治**：黄龙病、疮痂病、炭疽病、红蜘蛛、木虱等
- 💊 **营养价值**：维生素C、膳食纤维、健康功效等
- 📦 **采收贮藏**：采收标准、分级、保鲜处理、冷藏技术
- 📈 **产业信息**：赣南脐橙、秭归脐橙等主产区及市场行情
- 💬 **多轮对话**：支持上下文记忆，连续追问

## 系统架构

```
orange_agent_project/
├── app.py                    # Streamlit Web 应用入口
├── agents/
│   └── orange_agent.py       # LangGraph ReAct Agent
├── knowledge/
│   └── knowledge_base.py     # FAISS 向量知识库
├── tools/
│   └── search_tools.py       # 脐橙知识检索工具
├── config/
│   └── settings.py           # 配置管理
├── data/
│   └── orange_knowledge.txt  # 脐橙知识文档
├── tests/
│   └── test_knowledge_base.py # 单元测试
├── requirements.txt
└── .env.example
```

## 快速开始

### 1. 克隆并安装依赖

```bash
git clone https://github.com/caijei/orange_agent_project.git
cd orange_agent_project
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，填入您的 OpenAI API Key
```

`.env` 文件内容示例：
```
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
# 可选：使用兼容 OpenAI API 的第三方服务
# OPENAI_BASE_URL=https://your-endpoint/v1
# OPENAI_MODEL_NAME=gpt-4o-mini
```

### 3. 启动 Web 应用

```bash
streamlit run app.py
```

浏览器访问 `http://localhost:8501` 即可使用。

### 4. 运行测试

```bash
python -m pytest tests/ -v
```

## 技术栈

| 组件 | 技术 |
|------|------|
| Agent 框架 | [LangGraph](https://github.com/langchain-ai/langgraph) ReAct Agent |
| LLM | OpenAI GPT-4o-mini（可配置） |
| 向量数据库 | [FAISS](https://github.com/facebookresearch/faiss) |
| 嵌入模型 | OpenAI text-embedding-3-small（或本地模型） |
| Web UI | [Streamlit](https://streamlit.io/) |
| 文本切分 | LangChain Text Splitters |

## Agent 工作流程

```
用户提问
    ↓
LangGraph ReAct Agent
    ↓ (判断需要查询知识库)
orange_knowledge_search 工具
    ↓ (FAISS 相似度检索)
脐橙知识文档片段
    ↓
LLM 综合生成答案
    ↓
返回中文专业回答
```

## 本地嵌入模型（可选）

如果不希望使用 OpenAI 嵌入 API，可以使用本地中文嵌入模型：

```bash
pip install sentence-transformers
```

在 `.env` 中配置：
```
USE_LOCAL_EMBEDDINGS=true
LOCAL_EMBEDDING_MODEL=shibing624/text2vec-base-chinese
```

## 开发说明

- Python 3.10+
- 知识库文件位于 `data/orange_knowledge.txt`，可自行扩充内容
- 向量索引在首次运行时自动构建，保存于 `data/vector_store/`（已加入 `.gitignore`）
- 支持通过环境变量切换为任何兼容 OpenAI API 的服务（如讯飞星火、智谱 GLM、百度文心等）
