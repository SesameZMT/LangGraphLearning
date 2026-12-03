"""示例 12：生成草稿、人工审核、按审核结果分支。

运行：python 12_human_review.py
只有 main() 会读取终端输入；图本身通过 interrupt 把控制权交回调用者。
本示例只显示文本，不发送消息、不修改外部系统。
"""

from typing import Literal, TypedDict
from uuid import uuid4

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class ReviewState(TypedDict):
    question: str
    draft: str
    approved: bool
    edited_text: str
    final_text: str


def build_graph(model=None, *, checkpointer=None):
    """构建审核图；测试时可注入替身模型与 checkpointer。"""
    if model is None:
        from common import make_model

        model = make_model()
    if checkpointer is None:
        checkpointer = InMemorySaver()

    def draft(state: ReviewState):
        response = model.invoke([
            SystemMessage(content="你是技术助教，用不超过 120 字回答问题。"),
            HumanMessage(content=state["question"]),
        ])
        return {"draft": response.text}

    def review(state: ReviewState):
        # 恢复时此节点会从头执行，所以模型调用放在上面的独立节点。
        decision = interrupt({
            "question": "是否采用这份草稿？可在通过时提供 edited_text。",
            "draft": state["draft"],
        })
        if not isinstance(decision, dict) or not isinstance(
            decision.get("approved"), bool
        ):
            raise ValueError("恢复值必须是包含 approved 布尔值的字典。")
        edited_text = decision.get("edited_text", "")
        if not isinstance(edited_text, str):
            raise ValueError("edited_text 必须是字符串。")
        return {"approved": decision["approved"], "edited_text": edited_text}

    def route(state: ReviewState) -> Literal["accept", "reject"]:
        return "accept" if state["approved"] else "reject"

    def accept(state: ReviewState):
        return {"final_text": state["edited_text"].strip() or state["draft"]}

    def reject(state: ReviewState):
        return {"final_text": "审核未通过，草稿未被采用。"}

    builder = StateGraph(ReviewState)
    builder.add_node("draft", draft)
    builder.add_node("review", review)
    builder.add_node("accept", accept)
    builder.add_node("reject", reject)
    builder.add_edge(START, "draft")
    builder.add_edge("draft", "review")
    builder.add_conditional_edges("review", route)
    builder.add_edge("accept", END)
    builder.add_edge("reject", END)
    return builder.compile(checkpointer=checkpointer)


def main():
    graph = build_graph()
    config = {"configurable": {"thread_id": f"review-{uuid4().hex}"}}
    paused = graph.invoke(
        {"question": "用一句话说明 LangGraph 的节点与边分别负责什么。"},
        config=config,
    )
    pending = paused["__interrupt__"][0].value
    print("\n待审核草稿：\n" + pending["draft"])
    try:
        choice = input("\n是否采用？请输入 y / n：").strip().lower()
        while choice not in {"y", "n"}:
            choice = input("请输入 y 或 n：").strip().lower()
        edited_text = ""
        if choice == "y":
            edited_text = input("可选修改稿，直接回车保留原稿：").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n未提交审核结果。本例使用内存检查点，退出后暂停状态会丢失。")
        return

    # 必须复用 config 中的 thread_id。不要重新提交原始用户问题。
    result = graph.invoke(
        Command(resume={"approved": choice == "y", "edited_text": edited_text}),
        config=config,
    )
    print("\n最终结果：\n" + result["final_text"])


if __name__ == "__main__":
    main()
