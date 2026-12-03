"""示例 14：用 Send 动态展开任务，再合并每份文档的摘要。

运行：python 14_map_reduce.py
本例的每份文档调用模型一次；最后的排序和拼接由普通 Python 完成。
"""

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send


class SummaryItem(TypedDict):
    index: int
    summary: str


class SummaryState(TypedDict):
    documents: list[str]
    summaries: Annotated[list[SummaryItem], operator.add]
    final_text: str


class WorkerState(TypedDict):
    index: int
    document: str


def build_graph(model=None):
    """每次调用都是独立批次；不使用 checkpointer 累积上批摘要。"""
    if model is None:
        from common import make_model

        model = make_model()

    def dispatch(state: SummaryState) -> list[Send] | Literal["finish"]:
        if not state["documents"]:
            return "finish"
        return [
            Send("summarize_one", {"index": index, "document": document})
            for index, document in enumerate(state["documents"])
        ]

    def summarize_one(state: WorkerState):
        response = model.invoke([
            SystemMessage(content="把给定技术文本概括成一句中文，不添加文本没有的信息。"),
            HumanMessage(content=state["document"]),
        ])
        # 各 worker 只返回本次新增项，由 reducer 合并。
        return {"summaries": [{
            "index": state["index"],
            "summary": response.text,
        }]}

    def finish(state: SummaryState):
        # 并发任务的完成顺序不等于原始文档顺序；显式排序。
        ordered = sorted(state.get("summaries", []), key=lambda item: item["index"])
        text = "\n".join(
            f"{item['index'] + 1}. {item['summary']}" for item in ordered
        )
        return {"final_text": text or "没有输入文档。"}

    builder = StateGraph(SummaryState)
    builder.add_node("summarize_one", summarize_one)
    builder.add_node("finish", finish)
    builder.add_conditional_edges(START, dispatch, ["summarize_one", "finish"])
    builder.add_edge("summarize_one", "finish")
    builder.add_edge("finish", END)
    return builder.compile()


def main():
    documents = [
        "StateGraph 使用状态、节点与边定义工作流。节点读取状态并返回更新，边决定后续执行步骤。",
        "Checkpointer 保存线程内的图状态和执行进度，可用于多轮对话、中断恢复与调试。",
        "工具调用时，模型生成工具名称及参数，应用程序执行工具，再把工具结果交给模型。",
    ]
    result = build_graph().invoke(
        {"documents": documents, "summaries": []},
        config={"max_concurrency": 3},
    )
    print(result["final_text"])


if __name__ == "__main__":
    main()
