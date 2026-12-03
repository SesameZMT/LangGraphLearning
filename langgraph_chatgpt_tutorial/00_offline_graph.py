"""不使用模型，先看清 State、Node、Edge。运行时不需要 API Key。"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class TextState(TypedDict):
    raw_text: str
    clean_text: str
    length: int


def normalize(state: TextState):
    return {"clean_text": state["raw_text"].strip()}


def count(state: TextState):
    return {"length": len(state["clean_text"])}


def build_graph():
    builder = StateGraph(TextState)
    builder.add_node("normalize", normalize)
    builder.add_node("count", count)
    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "count")
    builder.add_edge("count", END)
    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()
    print(graph.invoke({"raw_text": "  LangGraph  "}))
