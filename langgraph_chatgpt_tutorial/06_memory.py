"""同一 thread_id 继续对话，另一个 thread_id 相互隔离。"""

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from common import make_model


def build_graph(model=None, checkpointer=None):
    llm = model if model is not None else make_model()

    def chat(state: MessagesState):
        reply = llm.invoke([
            SystemMessage(content="用中文回答；用户历史没有提供的个人信息不要猜测。"),
            *state["messages"],
        ])
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    saver = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=saver)


if __name__ == "__main__":
    graph = build_graph()
    config = {"configurable": {"thread_id": "student-1:conversation-1"}}
    graph.invoke({"messages": [("user", "我的项目是基于知识图谱的智能体。") ]}, config)
    result = graph.invoke({"messages": [("user", "我刚才说我的项目是什么？") ]}, config)
    print("同一会话：", result["messages"][-1].text)
    other = {"configurable": {"thread_id": "student-1:conversation-2"}}
    result2 = graph.invoke({"messages": [("user", "我刚才说我的项目是什么？") ]}, other)
    print("新会话：", result2["messages"][-1].text)
    print("会话 1 的消息数：", len(graph.get_state(config).values["messages"]))
