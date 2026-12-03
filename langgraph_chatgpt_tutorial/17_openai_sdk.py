"""直接在节点内使用 OpenAI SDK；说明 LangGraph 不强制使用 ChatOpenAI。"""

import os
from typing import TypedDict

from dotenv import load_dotenv
from openai import OpenAI
from langgraph.graph import END, START, StateGraph

from common import ROOT


class SDKState(TypedDict):
    question: str
    answer: str


def build_graph(client=None, model_name=None):
    load_dotenv(ROOT / ".env", override=False)
    sdk = client if client is not None else OpenAI(timeout=90, max_retries=2)
    model = model_name or os.getenv("OPENAI_MODEL", "gpt-6.2-sol")

    def answer(state: SDKState):
        response = sdk.responses.create(
            model=model,
            input=[
                {"role": "developer", "content": "用简明中文回答技术问题。"},
                {"role": "user", "content": state["question"]},
            ],
        )
        return {"answer": response.output_text}

    builder = StateGraph(SDKState)
    builder.add_node("answer", answer)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    return builder.compile()


if __name__ == "__main__":
    print(build_graph().invoke({"question": "为什么工作流中的节点可以只是普通 Python 函数？"})["answer"])
