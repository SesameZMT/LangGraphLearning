"""不使用模型，先看清 State、Node、Edge。运行时不需要 API Key。"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class TextState(TypedDict):
    raw_text: str
    clean_text: str
    length: int

# 去掉首尾空格
def normalize(state: TextState):
    return {"clean_text": state["raw_text"].strip()}

# 计算长度
def count(state: TextState):
    return {"length": len(state["clean_text"])}

# 将 clean_text 转为大写
def uppercase(state: TextState):
    return {"clean_text": state["clean_text"].upper()}


def build_graph():
    builder = StateGraph(TextState)
    builder.add_node("normalize", normalize)
    builder.add_node("count", count)
    builder.add_node("uppercase", uppercase)
    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "count")
    builder.add_edge("count", "uppercase")
    builder.add_edge("uppercase", END)
    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()
    print(graph.invoke({"raw_text": "  LangGraph  "}))
