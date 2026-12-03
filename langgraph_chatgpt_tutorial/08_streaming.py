"""统一使用 stream 的 v2 返回格式，同时显示文本和节点完成事件。"""

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from common import make_model


def build_graph(model=None):
    llm = model if model is not None else make_model()

    def chat(state: MessagesState):
        reply = llm.invoke([
            SystemMessage(content="用中文回答，篇幅控制在约 200 字。"),
            *state["messages"],
        ])
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()
    for part in graph.stream(
        {"messages": [("user", "解释状态、工具和记忆如何共同支持智能体。") ]},
        stream_mode=["messages", "updates"],
        version="v2",
    ):
        if part["type"] == "messages":
            chunk, metadata = part["data"]
            if metadata.get("langgraph_node") == "chat":
                print(chunk.text, end="", flush=True)
        elif part["type"] == "updates":
            print("\n已完成节点：", ", ".join(part["data"]))
    print()
