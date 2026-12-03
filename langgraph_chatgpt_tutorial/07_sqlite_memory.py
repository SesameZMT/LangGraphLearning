"""进程重启后仍能保留同一会话。每次运行输入一条消息。"""

import argparse

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

from common import ROOT, make_model


def build_graph(checkpointer, model=None):
    llm = model if model is not None else make_model()

    def chat(state: MessagesState):
        reply = llm.invoke([
            SystemMessage(content="用中文回答；依据当前会话已有信息，不要猜测用户资料。"),
            *state["messages"],
        ])
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    return builder.compile(checkpointer=checkpointer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("message", help="本轮用户消息")
    parser.add_argument("--thread", default="student-1:sqlite-demo")
    args = parser.parse_args()
    config = {"configurable": {"thread_id": args.thread}}
    with SqliteSaver.from_conn_string(str(ROOT / "checkpoints.sqlite")) as saver:
        graph = build_graph(saver)
        result = graph.invoke({"messages": [("user", args.message)]}, config)
        print(result["messages"][-1].text)


if __name__ == "__main__":
    main()
