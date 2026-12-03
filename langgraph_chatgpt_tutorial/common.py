"""所有在线示例共用的模型配置；不会在 import 时发起 API 请求。"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

ROOT = Path(__file__).resolve().parent


def make_model() -> ChatOpenAI:
    load_dotenv(ROOT / ".env", override=False)
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or key == "replace-with-your-api-key":
        raise RuntimeError("请复制 .env.example 为 .env，并填写自己的 OPENAI_API_KEY。")
    model = os.getenv("OPENAI_MODEL", "gpt-6.2-sol").strip()
    if not model:
        raise RuntimeError("OPENAI_MODEL 不能为空，请填写账户可用的模型 ID。")
    effort = os.getenv("OPENAI_REASONING_EFFORT", "medium").strip()
    options = {"reasoning": {"effort": effort}} if effort else {}
    return ChatOpenAI(
        model=model,
        api_key=key,
        use_responses_api=True,
        timeout=90,
        max_retries=2,
        **options,
    )
