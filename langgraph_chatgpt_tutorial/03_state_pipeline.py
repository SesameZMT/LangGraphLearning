"""自定义状态与顺序工作流：拟定提纲，再写讲解。两次模型调用。"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from common import make_model

# 保存主题、提纲和讲解的状态
class WritingState(TypedDict):
    topic: str
    outline: str
    answer: str
    review: str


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
    def review(state: WritingState):
        reply = llm.invoke([
            ("system", "检查给定讲解是否符合提纲，是否有错别字，是否包含示例。"),
            ("user", f"主题：{state['topic']}\n提纲：\n{state['outline']}\n讲解：\n{state['answer']}"),
        ])
        return {"review": reply.text}

    builder = StateGraph(WritingState)
    builder.add_node("plan", plan)
    builder.add_node("write", write)
    builder.add_node("review", review)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "write")
    builder.add_edge("write", "review")
    builder.add_edge("review", END)
    return builder.compile()


if __name__ == "__main__":
    result = build_graph().invoke({"topic": "为什么对话智能体需要状态"})
    print("提纲：", result["outline"])
    print("正文：", result["answer"])
    print("检查：", result["review"])
