"""自定义状态与顺序工作流：拟定提纲，再写讲解。两次模型调用。"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from common import make_model


class WritingState(TypedDict):
    topic: str
    outline: str
    answer: str


def build_graph(model=None):
    llm = model if model is not None else make_model()

    def plan(state: WritingState):
        reply = llm.invoke([
            ("system", "为初学者写三个要点的讲解提纲，不展开正文。"),
            ("user", state["topic"]),
        ])
        return {"outline": reply.text}

    def write(state: WritingState):
        reply = llm.invoke([
            ("system", "依据给定提纲写简明中文讲解，附一个小例子。"),
            ("user", f"主题：{state['topic']}\n提纲：\n{state['outline']}"),
        ])
        return {"answer": reply.text}

    builder = StateGraph(WritingState)
    builder.add_node("plan", plan)
    builder.add_node("write", write)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "write")
    builder.add_edge("write", END)
    return builder.compile()


if __name__ == "__main__":
    result = build_graph().invoke({"topic": "为什么对话智能体需要状态"})
    print("提纲：", result["outline"])
    print("正文：", result["answer"])
