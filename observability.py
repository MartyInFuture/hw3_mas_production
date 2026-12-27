import os

from dotenv import load_dotenv

PROJECT_NAME = "hw3-repair-mas"


def enable_tracing() -> None:
    """LangChain сам надсилає трейси в LangSmith, якщо задані ці змінні оточення."""
    load_dotenv()
    has_key = bool(os.getenv("LANGSMITH_API_KEY"))
    os.environ["LANGSMITH_TRACING"] = str(has_key).lower()
    os.environ["LANGSMITH_PROJECT"] = PROJECT_NAME
    print("LangSmith:", "увімкнено" if has_key else "вимкнено, немає LANGSMITH_API_KEY")
