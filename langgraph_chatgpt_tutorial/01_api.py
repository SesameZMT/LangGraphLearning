"""仅调用 OpenAI 模型，先确认账户、网络和模型配置。"""

from common import make_model


def main():
    llm = make_model()
    response = llm.invoke([
        ("system", "你是 Python 教学助手，用简明中文回答。"),
        ("user", "用两句话解释 LangGraph 的用途。"),
    ])
    print(response.text)
    print("Token 用量：", response.usage_metadata)


if __name__ == "__main__":
    main()
