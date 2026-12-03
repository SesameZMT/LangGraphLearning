"""示例 15：为可安全重试的只读节点设置 RetryPolicy。

运行：python 15_retry.py
完全本地运行，不需要 API Key，不会产生模型调用费用。
node_attempt 使用本教程已核对的 LangGraph 1.2.25 Runtime 接口。
"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import RetryPolicy


class ReadState(TypedDict):
    resource: str
    result: str
    attempts: int


def build_graph(*, failures_before_success: int = 2):
    """模拟前 N 次读取失败；每次新的图调用都会重新从第 1 次尝试开始。"""
    if failures_before_success < 0:
        raise ValueError("failures_before_success 不能为负数。")

    def read_resource(state: ReadState, runtime: Runtime):
        # 这是运行时记录的节点重试次数，不是自己更新 State 得到的计数。
        # 节点抛出异常时，它没有成功返回的状态更新不会提交。
        attempt = runtime.execution_info.node_attempt
        print(f"读取 {state['resource']}，第 {attempt} 次尝试")
        if attempt <= failures_before_success:
            raise ConnectionError("模拟临时连接故障")
        return {
            "result": "本地演示内容：服务恢复，读取成功。",
            "attempts": attempt,
        }

    builder = StateGraph(ReadState)
    builder.add_node(
        "read_resource",
        read_resource,
        retry_policy=RetryPolicy(
            max_attempts=3,  # 包括第一次调用，因此最多重试两次。
            initial_interval=0.05,
            backoff_factor=2.0,
            max_interval=0.1,
            jitter=False,
            retry_on=(ConnectionError,),
        ),
    )
    builder.add_edge(START, "read_resource")
    builder.add_edge("read_resource", END)
    return builder.compile()


def main():
    graph = build_graph()
    result = graph.invoke({"resource": "demo-document"})
    print(result["result"])
    print("共尝试次数：", result["attempts"])


if __name__ == "__main__":
    main()
