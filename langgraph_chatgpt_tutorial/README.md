# LangGraph 与 OpenAI API 教程示例

完整教程见 [TUTORIAL.md](TUTORIAL.md)，按示例 00 到 18 从浅入深学习。

## 安装

建议 Python 3.11 或 3.12。进入本目录后：

```bash
python -m venv .venv
```

激活环境后执行：

```bash
python -m pip install -r requirements.txt
```

复制 `.env.example` 为 `.env`，填写自己的 API Key 和可用模型 ID。
Windows PowerShell 可使用 `Copy-Item .env.example .env`，Linux/macOS 用 `cp .env.example .env`。
也可不激活环境，直接用 Windows 的 `.\.venv\Scripts\python.exe` 或 Linux/macOS 的 `.venv/bin/python`。

`requirements.txt` 固定直接依赖版本；`requirements-lock.txt` 保存验证环境的全部依赖版本。
模型使用 Responses API，默认示例模型为 `gpt-6.2-sol`，模型能力与账户权限需按实际情况确认。

## 先运行这三个命令

```bash
python offline_smoke.py
python 00_offline_graph.py
python 01_api.py
```

前两个命令不需要 API Key。第三个命令才会实际调用 OpenAI；后续在线示例也会消耗 API 用量。

## 示例索引

| 文件 | 内容 |
|---|---|
| 00_offline_graph.py | 纯 Python 状态、节点与边 |
| 01_api.py | 单独测试 OpenAI 模型调用 |
| 02_chat_graph.py | 最小模型图 |
| 03_state_pipeline.py | 自定义状态与顺序工作流 |
| 04_routing.py | Pydantic 结构化输出与条件路由 |
| 05_tools.py | ToolNode 真实执行本地计算工具 |
| 06_memory.py | InMemorySaver 与线程隔离 |
| 07_sqlite_memory.py | SQLite 磁盘持久化 |
| 08_streaming.py | stream v2 文本与节点事件 |
| 09_async.py | 异步节点与有限并发 |
| 10_parallel.py | 固定并行分支、reducer 与汇合 |
| 11_rag.py | 关键词教学知识库、多轮改写和回答 |
| 12_human_review.py | 人工暂停、修改、批准或拒绝 |
| 13_long_term_store.py | 跨线程读取已确认偏好 |
| 14_map_reduce.py | Send 动态并行摘要 |
| 15_retry.py | 纯本地有限重试演示 |
| 16_subgraph.py | 子图与父图状态边界 |
| 17_openai_sdk.py | 节点直接使用 OpenAI SDK |
| 18_image_input.py | 本地图片消息输入 |

特殊运行命令：

```bash
python 07_sqlite_memory.py "我的项目叫知识图谱助手。"
python 07_sqlite_memory.py "我的项目叫什么？"
python 18_image_input.py diagram.png --question "解释这张图。"
```

12 会在终端等待人工输入；18 需要自己的图片文件。其它编号脚本可以直接 `python 文件名.py`。

## 验证范围

真实 LangGraph 与 SQLite 的 14 项离线测试全部通过；使用替身模型，不调用真实 OpenAI，不验证账户、网络或生成质量。详见 [VALIDATION.md](VALIDATION.md)。

`11_rag.py` 使用小型内置资料与关键词检索，没有实际连接 Neo4j、Graphiti 或 Milvus。教程说明如何把这些检索节点替换成你自己的数据源。
