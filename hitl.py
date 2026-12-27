"""Підтвердження ризикових дій людиною (Human-in-the-Loop)."""
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.types import interrupt

RISKY_TOOLS = {"delete_item"}
REJECTED_TEXT = "Користувач відхилив дію. Нічого не виконано, не повторюй спробу."
EDITED_TEXT = "Користувач змінив параметри дії під час підтвердження, виконую його варіант замість початкового."


def needs_approval(message: AIMessage) -> bool:
    return any(call["name"] in RISKY_TOOLS for call in message.tool_calls)


def ask_human(call: dict) -> dict:
    """Зупиняє граф. Рішення: {"action": "approve" | "reject"} або {"action": "edit", "args": {...}}."""
    return interrupt({"question": "Підтвердити ризикову дію?", "tool": call["name"], "args": call["args"]})


def review_calls(message: AIMessage) -> list[AnyMessage]:
    """Повертає той самий виклик tools (з правками людини) або відмови, якщо хоч одну дію відхилено."""
    reviewed = []
    content = message.content
    for call in message.tool_calls:
        if call["name"] in RISKY_TOOLS:
            decision = ask_human(call)
            if decision["action"] == "reject":
                return [ToolMessage(REJECTED_TEXT, tool_call_id=skipped["id"]) for skipped in message.tool_calls]
            if decision["action"] == "edit":
                call = {**call, "args": {**call["args"], **decision["args"]}}
                content = EDITED_TEXT  # інакше модель побачить чужий результат і повторить початкову дію
        reviewed.append(call)
    return [message.model_copy(update={"content": content, "tool_calls": reviewed})]
