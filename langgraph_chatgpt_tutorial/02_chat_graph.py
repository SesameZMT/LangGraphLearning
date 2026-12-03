"""第一个模型节点：START -> chat -> END。"""

from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from common import make_model


def build_graph(model=None):
    llm = model if model is not None else make_model()

    def chat(state: MessagesState):
        reply = llm.invoke([
            SystemMessage(content="你是耐心的 Python 教学助手，用中文回答。"),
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
    result = graph.invoke({"messages": [("user", "举例说明 State、Node 和 Edge。")]})
    # 打印result["messages"]每一个元素的text属性和type属性
    for message in result["messages"]:
        print(f"{message.type}: {message.text}")
    # 没加checkpointer，所以每次运行都会重新调用模型，得到不同的回答
    result = graph.invoke({"messages": [("user", "请将上一个回答翻译成英文。")]})
    for message in result["messages"]:
        print(f"{message.type}: {message.text}")