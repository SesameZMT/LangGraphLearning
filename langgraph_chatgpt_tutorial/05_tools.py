"""工具调用循环：模型请求工具 -> 本地执行 -> 交回模型。"""

from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from common import make_model


@tool
def multiply(a: int, b: int) -> int:
    """计算两个整数的乘积。"""
    return a * b


@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和。"""
    return a + b


def build_graph(model=None):
    llm = model if model is not None else make_model()
    tools = [multiply, add]
    tool_model = llm.bind_tools(tools, strict=True)

    def assistant(state: MessagesState):
        reply = tool_model.invoke([
            SystemMessage(content="算术计算必须调用给定工具。读取工具结果后再回答，不要重复已经完成的计算。"),
            *state["messages"],
        ])
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")
    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()
    result = graph.invoke(
        {"messages": [("user", "请使用工具计算 12345 乘以 6789，再加 100。") ]},
        config={"recursion_limit": 12},
    )
    for message in result["messages"]:
        message.pretty_print()
