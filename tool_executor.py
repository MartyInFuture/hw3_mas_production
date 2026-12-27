from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.prebuilt import ToolNode

from guardrails import tool_guardrail


class ToolExecutor:
    """Виконує виклики tools, але лише з дозволеного агенту списку."""

    def __init__(self, agent_name: str, tools: list[BaseTool]):
        self.agent_name = agent_name
        self.tool_node = ToolNode(tools, handle_tool_errors=True)

    async def run(self, message: AIMessage) -> list[ToolMessage]:
        if not all(tool_guardrail(self.agent_name, call["name"]) for call in message.tool_calls):
            denial = f"Заблоковано: агент {self.agent_name} не має доступу до цього інструмента."
            return [ToolMessage(denial, tool_call_id=call["id"], status="error") for call in message.tool_calls]
        output = await self.tool_node.ainvoke({"messages": [message]})
        # MCP повертає список блоків зі службовими полями, а моделі потрібен лише текст.
        return [result.model_copy(update={"content": result.text}) for result in output["messages"]]
