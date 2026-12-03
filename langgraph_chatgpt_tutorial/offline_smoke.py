"""无需 API Key 的流程验证：python offline_smoke.py。

这里运行真实 LangGraph，替身模型只提供预设回复，不测试真实模型的生成质量。
覆盖状态合并、工具执行、会话隔离、SQLite 重开、流式、并行、RAG 刷新和中断恢复。
"""

import ast
import asyncio
import base64
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
from threading import Lock
from types import SimpleNamespace
import unittest

# 离线验证不向追踪服务发送数据。
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def load_lesson(prefix):
    """编号文件名不能用普通 import 语法，按文件路径加载即可。"""
    matches = sorted(ROOT.glob(f"{prefix}_*.py"))
    if len(matches) != 1:
        raise AssertionError(f"应找到一个 {prefix} 示例，实际为 {matches}")
    path = matches[0]
    name = f"tutorial_test_{path.stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class StubModel:
    """线程安全的简单替身；每次调用创建新消息，保留图自己的 ID 分配机制。"""

    def __init__(self, responses=None, reply_function=None):
        self.responses = list(responses or ["离线回复"])
        self.reply_function = reply_function
        self.calls = []
        self.lock = Lock()

    def invoke(self, messages):
        with self.lock:
            index = len(self.calls)
            self.calls.append(list(messages))
            if self.reply_function is not None:
                value = self.reply_function(messages)
            else:
                value = self.responses[index % len(self.responses)]
        return value.model_copy(deep=True) if isinstance(value, AIMessage) else AIMessage(content=value)

    async def ainvoke(self, messages):
        return self.invoke(messages)

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = tools
        return self


class TutorialSmokeTests(unittest.TestCase):
    def test_01_syntax_and_imports(self):
        for path in ROOT.glob("*.py"):
            with self.subTest(file=path.name):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for number in range(19):
            with self.subTest(lesson=number):
                load_lesson(f"{number:02d}")

    def test_02_minimal_and_sequential_graphs(self):
        result = load_lesson("00").build_graph().invoke({"raw_text": "  LangGraph  "})
        self.assertEqual((result["clean_text"], result["length"]), ("LangGraph", 9))
        result = load_lesson("02").build_graph(StubModel()).invoke({"messages": [("user", "你好")]})
        self.assertEqual([message.type for message in result["messages"]], ["human", "ai"])
        model = StubModel(["第一步提纲", "第二步正文"])
        result = load_lesson("03").build_graph(model).invoke({"topic": "状态"})
        self.assertEqual((result["outline"], result["answer"]), ("第一步提纲", "第二步正文"))
        self.assertIn("第一步提纲", model.calls[1][-1][1])

    def test_03_both_conditional_routes(self):
        lesson = load_lesson("04")
        for route in ("explain", "code"):
            with self.subTest(route=route):
                decision = lesson.Decision(route=route, reason="测试分支")
                classifier = SimpleNamespace(invoke=lambda messages, value=decision: value)
                model = StubModel([f"完成 {route}"])
                graph = lesson.build_graph(model, classifier=classifier)
                updates = list(graph.stream({"question": "示例问题"}, stream_mode="updates", version="v2"))
                nodes = [name for part in updates for name in part["data"]]
                self.assertEqual(nodes, ["classify", route])
                self.assertEqual(len(model.calls), 1)

    def test_04_tools_execute_and_return_to_model(self):
        first = AIMessage(content="", tool_calls=[{
            "name": "multiply", "args": {"a": 12345, "b": 6789}, "id": "call-multiply",
        }])
        second = AIMessage(content="", tool_calls=[{
            "name": "add", "args": {"a": 83810205, "b": 100}, "id": "call-add",
        }])
        model = StubModel([first, second, "结果为 83810305。"])
        result = load_lesson("05").build_graph(model).invoke(
            {"messages": [("user", "计算 12345 * 6789 + 100")]},
            config={"recursion_limit": 12},
        )
        tools = [message for message in result["messages"] if message.type == "tool"]
        self.assertEqual([message.content for message in tools], ["83810205", "83810305"])
        self.assertEqual([message.tool_call_id for message in tools], ["call-multiply", "call-add"])
        self.assertEqual(len(model.calls), 3)
        self.assertEqual(result["messages"][-1].text, "结果为 83810305。")

    def test_05_threads_accumulate_and_isolate_messages(self):
        graph = load_lesson("06").build_graph(StubModel())
        first = {"configurable": {"thread_id": "test:first"}}
        second = {"configurable": {"thread_id": "test:second"}}
        graph.invoke({"messages": [("user", "我研究知识图谱。")]}, first)
        result = graph.invoke({"messages": [("user", "我研究什么？")]}, first)
        self.assertEqual(len(result["messages"]), 4)
        other = graph.invoke({"messages": [("user", "另一个会话")]}, second)
        self.assertEqual(len(other["messages"]), 2)
        self.assertNotIn("我研究知识图谱。", [message.text for message in other["messages"]])
        self.assertEqual(len(graph.get_state(first).values["messages"]), 4)

    def test_06_sqlite_state_survives_connection_reopen(self):
        lesson = load_lesson("07")
        config = {"configurable": {"thread_id": "test:disk"}}
        with tempfile.TemporaryDirectory() as directory:
            database = str(Path(directory) / "checkpoints.sqlite")
            with SqliteSaver.from_conn_string(database) as saver:
                graph = lesson.build_graph(saver, model=StubModel(["记下了"]))
                graph.invoke({"messages": [("user", "项目名称是星图。")]}, config)
            # 新建 saver 和 graph，确保不是在复用旧进程内的图状态。
            with SqliteSaver.from_conn_string(database) as saver:
                model = StubModel(["项目名称是星图。"])
                graph = lesson.build_graph(saver, model=model)
                self.assertEqual(len(graph.get_state(config).values["messages"]), 2)
                result = graph.invoke({"messages": [("user", "项目叫什么？")]}, config)
                self.assertEqual(len(result["messages"]), 4)
                self.assertIn("项目名称是星图。", [message.text for message in model.calls[0]])

    def test_07_stream_v2_and_async_nodes(self):
        graph = load_lesson("08").build_graph(FakeListChatModel(responses=["逐字输出"]))
        parts = list(graph.stream(
            {"messages": [("user", "开始")]},
            stream_mode=["messages", "updates"], version="v2",
        ))
        tokens = [part["data"][0].text for part in parts if part["type"] == "messages"]
        self.assertEqual("".join(tokens), "逐字输出")
        self.assertEqual(sum("chat" in part["data"] for part in parts if part["type"] == "updates"), 1)
        async_graph = load_lesson("09").build_graph(StubModel(["异步完成"]))
        result = asyncio.run(async_graph.ainvoke({"messages": [("user", "异步问题")]}))
        self.assertEqual(result["messages"][-1].text, "异步完成")

    def test_08_parallel_join_has_both_sources_once(self):
        model = StubModel(["已经汇总两路资料。"])
        result = load_lesson("10").build_graph(model).invoke({"question": "如何保存记忆？", "evidence": []})
        self.assertEqual({item["id"] for item in result["evidence"]}, {"notes-1", "faq-1"})
        self.assertEqual(len(model.calls), 1)
        prompt = model.calls[0][0][1]
        self.assertIn("[notes-1]", prompt)
        self.assertIn("[faq-1]", prompt)

    def test_09_rag_refreshes_documents_and_handles_empty_hits(self):
        model = StubModel(["第一轮回答 [N2]", "SQLite 重启", "第二轮回答 [F1]", "火星卫星天气"])
        graph = load_lesson("11").build_graph(model)
        config = {"configurable": {"thread_id": "test:rag"}}
        first = graph.invoke({"messages": [("user", "Checkpointer 是什么？")]}, config)
        self.assertEqual([doc["id"] for doc in first["note_docs"]], ["N2"])
        second = graph.invoke({"messages": [("user", "重启后呢？")]}, config)
        self.assertEqual(second["query"], "SQLite 重启")
        self.assertEqual(second["note_docs"], [])
        self.assertEqual([doc["id"] for doc in second["faq_docs"]], ["F1"])
        third = graph.invoke({"messages": [("user", "聊一个没有收录的主题")]}, config)
        self.assertEqual(third["note_docs"], [])
        self.assertEqual(third["faq_docs"], [])
        self.assertIn("没有检索到相关资料", third["messages"][-1].text)
        self.assertEqual(len(model.calls), 4)  # 无命中时没有再调用回答模型。

    def test_10_review_pauses_resumes_and_does_not_redraft(self):
        lesson = load_lesson("12")
        for approved in (True, False):
            with self.subTest(approved=approved):
                model = StubModel(["原始草稿"])
                graph = lesson.build_graph(model)
                config = {"configurable": {"thread_id": f"test:review:{approved}"}}
                paused = graph.invoke({"question": "介绍节点"}, config)
                self.assertEqual(paused["__interrupt__"][0].value["draft"], "原始草稿")
                self.assertNotIn("final_text", paused)
                finished = graph.invoke(Command(resume={
                    "approved": approved, "edited_text": "人工修改后的内容",
                }), config)
                self.assertEqual(len(model.calls), 1)
                self.assertEqual(finished["final_text"], "人工修改后的内容" if approved else "审核未通过，草稿未被采用。")

    def test_11_store_shares_preferences_without_merging_threads(self):
        lesson = load_lesson("13")
        store = InMemoryStore()
        store.put(("users", "alice", "preferences"), "answer_style", {"text": "偏好中文短答案"})
        graph = lesson.build_graph(StubModel(), store=store)
        for thread in ("alice:1", "alice:2"):
            result = graph.invoke(
                {"messages": [("user", "介绍 Store")]},
                {"configurable": {"thread_id": thread}},
                context=lesson.Context(user_id="alice"),
            )
            self.assertEqual(result["profile"], "偏好中文短答案")
            self.assertEqual(len(result["messages"]), 2)
        other = graph.invoke(
            {"messages": [("user", "介绍 Store")]},
            {"configurable": {"thread_id": "bob:1"}},
            context=lesson.Context(user_id="bob"),
        )
        self.assertEqual(other["profile"], "没有已保存的偏好。")

    def test_12_send_map_reduce_and_empty_batch(self):
        model = StubModel(reply_function=lambda messages: "摘要：" + messages[-1].text)
        graph = load_lesson("14").build_graph(model)
        result = graph.invoke({"documents": ["甲文档", "乙文档", "丙文档"], "summaries": []}, {"max_concurrency": 2})
        self.assertEqual(len(result["summaries"]), 3)
        self.assertEqual(result["final_text"], "1. 摘要：甲文档\n2. 摘要：乙文档\n3. 摘要：丙文档")
        self.assertEqual(len(model.calls), 3)
        empty = graph.invoke({"documents": [], "summaries": []})
        self.assertEqual(empty["final_text"], "没有输入文档。")
        self.assertEqual(empty["summaries"], [])
        self.assertEqual(len(model.calls), 3)

    def test_13_retry_limit_and_subgraph_boundaries(self):
        lesson = load_lesson("15")
        with contextlib.redirect_stdout(io.StringIO()) as output:
            graph = lesson.build_graph()
            result = graph.invoke({"resource": "本地资料"})
            again = graph.invoke({"resource": "本地资料"})
        self.assertEqual((result["attempts"], again["attempts"]), (3, 3))
        self.assertEqual(len(output.getvalue().splitlines()), 6)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(ConnectionError):
                lesson.build_graph(failures_before_success=3).invoke({"resource": "仍然离线"})
        self.assertEqual(len(output.getvalue().splitlines()), 3)
        result = load_lesson("16").build_graph(StubModel(["内部提纲", "对子图的解释"])).invoke({"topic": " 子图 "})
        self.assertEqual(result["topic"], "子图")
        self.assertNotIn("outline", result)
        self.assertIn("对子图的解释", result["final_text"])

    def test_14_sdk_adapter_and_image_payload(self):
        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            return SimpleNamespace(output_text="SDK 替身回复")

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        graph = load_lesson("17").build_graph(client=client, model_name="offline-test-model")
        result = graph.invoke({"question": "介绍 SDK"})
        self.assertEqual(result["answer"], "SDK 替身回复")
        self.assertEqual(requests[0]["model"], "offline-test-model")
        lesson = load_lesson("18")
        png_bytes = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jXioAAAAASUVORK5CYII=")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.png"
            path.write_bytes(png_bytes)
            message = lesson.image_message(str(path), "解释图片")
            url = message.content[1]["image_url"]["url"]
            self.assertTrue(url.startswith("data:image/png;base64,"))
            self.assertEqual(base64.b64decode(url.split(",", 1)[1]), png_bytes)
            result = lesson.build_graph(StubModel(["图片输入已进入节点"])).invoke({"messages": [message]})
            self.assertEqual(result["messages"][-1].text, "图片输入已进入节点")


if __name__ == "__main__":
    print("离线检查使用替身模型，不验证 OpenAI 账户权限、网络或真实模型输出。", flush=True)
    unittest.main(verbosity=2)
