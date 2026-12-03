"""异步模型节点；用 Semaphore 限制三个独立请求的并发。"""

import asyncio

from langgraph.graph import END, START, MessagesState, StateGraph

from common import make_model


def build_graph(model=None):
    llm = model if model is not None else make_model()

    async def chat(state: MessagesState):
        reply = await llm.ainvoke([
            ("system", "用简明中文回答，不超过三句话。"),
            *state["messages"],
        ])
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("chat", chat)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    return builder.compile()


async def main():
    graph = build_graph()
    semaphore = asyncio.Semaphore(2)

    async def ask(question):
        async with semaphore:
            result = await graph.ainvoke({"messages": [("user", question)]})
            return question, result["messages"][-1].text

    questions = ["什么是节点？", "什么是状态？", "什么是条件边？"]
    for question, answer in await asyncio.gather(*(ask(q) for q in questions)):
        print(f"\n问题：{question}\n回答：{answer}")


if __name__ == "__main__":
    asyncio.run(main())
