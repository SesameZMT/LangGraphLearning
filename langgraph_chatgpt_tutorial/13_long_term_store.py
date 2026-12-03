"""示例 13：使用 Store 在不同 thread 中读取同一用户的已确认偏好。

运行：python 13_long_term_store.py
这里用预先确认的偏好说明读写机制，不让模型自行猜测用户事实。
InMemoryStore 可跨线程共享，但程序退出后会丢失数据。
"""

from dataclasses import dataclass

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore


@dataclass
class Context:
    """每次调用传入的身份信息；实际服务应从鉴权结果取得 user_id。"""

    user_id: str


class ChatState(MessagesState):
    profile: str


def build_graph(model=None, *, store=None, checkpointer=None):
    """Store 与 checkpointer 各司其职，可同时注入。"""
    if model is None:
        from common import make_model

        model = make_model()
    if store is None:
        store = InMemoryStore()
    if checkpointer is None:
        checkpointer = InMemorySaver()

    def load_profile(state: ChatState, runtime: Runtime[Context]):
        namespace = ("users", runtime.context.user_id, "preferences")
        # 精确键查询；没有配置 embedding，所以这里不是语义检索。
        item = runtime.store.get(namespace, "answer_style")
        return {"profile": item.value["text"] if item else "没有已保存的偏好。"}

    def answer(state: ChatState):
        response = model.invoke([
            SystemMessage(content=(
                "你是技术助教。以下是用户明确确认的回答形式偏好：\n"
                + state["profile"]
            )),
            *state["messages"],
        ])
        return {"messages": [response]}

    builder = StateGraph(ChatState, context_schema=Context)
    builder.add_node("load_profile", load_profile)
    builder.add_node("answer", answer)
    builder.add_edge(START, "load_profile")
    builder.add_edge("load_profile", "answer")
    builder.add_edge("answer", END)
    return builder.compile(store=store, checkpointer=checkpointer)


def main():
    store = InMemoryStore()
    user_id = "tutorial-user"
    namespace = ("users", user_id, "preferences")
    # 用固定 key 写入或覆盖，适合单份已确认偏好，不会反复追加相同条目。
    store.put(namespace, "answer_style", {
        "text": "请用中文，先给结论，再给一个简短例子。",
        "source": "用户明确确认",
    })
    graph = build_graph(store=store)

    for thread_id, question in [
        ("store-chat-1", "LangGraph 的 State 有什么作用？"),
        ("store-chat-2", "ToolNode 有什么作用？"),
    ]:
        config = {"configurable": {"thread_id": thread_id}}
        result = graph.invoke(
            {"messages": [("user", question)]},
            config=config,
            context=Context(user_id=user_id),
        )
        print(f"\n会话：{thread_id}")
        print("读到的偏好：", result["profile"])
        print(result["messages"][-1].text)
        print("本会话消息数：", len(result["messages"]))

    print("\n两个会话分别保存各自的消息，但读取同一用户的偏好。")


if __name__ == "__main__":
    main()
