import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

MODEL_NAME = "openai/gpt-6-luna"
API_URL = "https://openrouter.ai/api/v1"
MAX_OUTPUT_TOKENS = 6000


def create_llm() -> ChatOpenAI:
    load_dotenv()
    return ChatOpenAI(
        model=MODEL_NAME,
        base_url=API_URL,
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_tokens=MAX_OUTPUT_TOKENS,
        reasoning_effort="low",
    )
