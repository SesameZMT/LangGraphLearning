"""示例 16：把“拟提纲、写解释”封装为子图，嵌入父图。

运行：python 16_subgraph.py
父图与子图通过同名的 topic、explanation 字段交换数据。
outline 只存在于子图内部，本例合计调用模型两次。
"""

from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph


class ExplanationState(TypedDict):
    topic: str
    outline: str
    explanation: str


class ParentState(TypedDict):
    topic: str
    explanation: str
    final_text: str


def build_explanation_subgraph(model):
    """子图自己的中间状态不必全部暴露给父图。"""
    def plan(state: ExplanationState):
        response = model.invoke([
            SystemMessage(content="你是技术助教。为给定主题列出三点简短讲解提纲。"),
            HumanMessage(content=state["topic"]),
        ])
        return {"outline": response.text}

    def explain(state: ExplanationState):
        response = model.invoke([
            SystemMessage(content="根据主题和提纲，用中文作 150 字以内的解释，包含一个例子。"),
            HumanMessage(content=(
                f"主题：{state['topic']}\n提纲：\n{state['outline']}"
            )),
        ])
        return {"explanation": response.text}

    child = StateGraph(ExplanationState)
    child.add_node("plan", plan)
    child.add_node("explain", explain)
    child.add_edge(START, "plan")
    child.add_edge("plan", "explain")
    child.add_edge("explain", END)
    return child.compile()


def build_graph(model=None):
    """把已编译的子图直接作为父图的一个节点。"""
    if model is None:
        from common import make_model

        model = make_model()

    def prepare(state: ParentState):
        topic = state["topic"].strip()
        if not topic:
            raise ValueError("topic 不能为空。")
        return {"topic": topic}

    def finalize(state: ParentState):
        return {"final_text": f"主题：{state['topic']}\n\n{state['explanation']}"}

    builder = StateGraph(ParentState)
    builder.add_node("prepare", prepare)
    builder.add_node("lesson", build_explanation_subgraph(model))
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "lesson")
    builder.add_edge("lesson", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile()


def main():
    graph = build_graph()
    result = graph.invoke({"topic": "LangGraph 中的 reducer 为什么有用？"})
    print(result["final_text"])
    print("\n父图最终状态字段：", sorted(result))


if __name__ == "__main__":
    main()
