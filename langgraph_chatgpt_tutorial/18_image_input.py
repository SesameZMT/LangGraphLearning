"""把本地图片转为 data URL，经 HumanMessage 交给支持视觉的模型。"""

import argparse
import base64
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph

from common import make_model


def image_message(image_path: str, question: str) -> HumanMessage:
    path = Path(image_path)
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(path.suffix.lower())
    if mime is None:
        raise ValueError("本示例仅接收 PNG、JPEG、WebP 图片。")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return HumanMessage(content=[
        {"type": "text", "text": question},
        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
    ])


def build_graph(model=None):
    llm = model if model is not None else make_model()

    def inspect_image(state: MessagesState):
        reply = llm.invoke([
            SystemMessage(content="用中文描述图片中有证据支持的信息；看不清的文字或细节明确说明。"),
            *state["messages"],
        ])
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("inspect_image", inspect_image)
    builder.add_edge(START, "inspect_image")
    builder.add_edge("inspect_image", END)
    return builder.compile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="要分析的本地图片路径")
    parser.add_argument("--question", default="这张图片主要表达了什么？")
    args = parser.parse_args()
    result = build_graph().invoke({"messages": [image_message(args.image, args.question)]})
    print(result["messages"][-1].text)
