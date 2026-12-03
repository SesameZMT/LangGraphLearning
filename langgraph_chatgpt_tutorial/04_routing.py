"""用结构化输出选择讲解分支或代码分支。"""

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from common import make_model


class Decision(BaseModel):
    route: Literal["explain", "code"] = Field(description="概念讲解选 explain，编程实现选 code。")
    reason: str = Field(description="一句话说明分类依据。")


class RouteState(TypedDict):
    question: str
    route: str
    reason: str
    answer: str


def build_graph(model=None, classifier=None):
    llm = model if model is not None else make_model()
    router = classifier if classifier is not None else llm.with_structured_output(
        Decision, method="json_schema", strict=True,
    )

    def classify(state: RouteState):
        decision = router.invoke([
            ("system", "判断用户主要需要概念讲解还是编程实现。"),
            ("user", state["question"]),
        ])
        return {"route": decision.route, "reason": decision.reason}

    def explain(state: RouteState):
        reply = llm.invoke([
            ("system", "用生活类比和简明中文讲解，避免大量代码。"),
            ("user", state["question"]),
        ])
        return {"answer": reply.text}

    def code(state: RouteState):
        reply = llm.invoke([
            ("system", "给出可以运行的 Python 示例，并解释输入与输出。"),
            ("user", state["question"]),
        ])
        return {"answer": reply.text}

    builder = StateGraph(RouteState)
    builder.add_node("classify", classify)
    builder.add_node("explain", explain)
    builder.add_node("code", code)
    builder.add_edge(START, "classify")
    builder.add_conditional_edges(
        "classify", lambda state: state["route"],
        {"explain": "explain", "code": "code"},
    )
    builder.add_edge("explain", END)
    builder.add_edge("code", END)
    return builder.compile()


if __name__ == "__main__":
    result = build_graph().invoke({"question": "写一个 Python 函数判断整数是不是素数。"})
    print("分支：", result["route"], "依据：", result["reason"])
    print(result["answer"])
