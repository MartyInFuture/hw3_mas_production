from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from hitl import needs_approval, review_calls
from safety import stop_reason
from state import AgentState
from tool_executor import ToolExecutor
from trajectory_logger import TrajectoryLogger


def route_agent(state: AgentState) -> str:
    if state["completed"]:
        return END
    return "stop" if stop_reason(state) else "approval"


def route_approval(state: AgentState) -> str:
    """Після відмови останнім стоїть ToolMessage, тому виконувати вже нічого."""
    return "tools" if isinstance(state["messages"][-1], AIMessage) else "agent"


class ReactAgent:
    """Цикл LLM -> tools -> LLM із підтвердженням ризикових дій і захистом від зациклення."""

    def __init__(self, name: str, llm: BaseChatModel, tools: list[BaseTool], system_prompt: str):
        self.name = name
        self.model = llm.bind_tools(tools) if tools else llm
        self.executor = ToolExecutor(name, tools)
        self.system_message = SystemMessage(system_prompt)
        self.logger = TrajectoryLogger(name)

    async def agent_node(self, state: AgentState) -> dict:
        response = await self.model.ainvoke([self.system_message, *state["messages"]])
        return {
            "messages": [response],
            "step_count": state["step_count"] + 1,
            "completed": not response.tool_calls,
            "trajectory": [self.logger.record("agent", response.text, response.tool_calls)],
        }

    def approval_node(self, state: AgentState) -> dict:
        message = state["messages"][-1]
        if not needs_approval(message):
            return {}
        reviewed = review_calls(message)
        decision = "approved" if isinstance(reviewed[0], AIMessage) else "rejected"
        calls = reviewed[0].tool_calls if decision == "approved" else []
        return {"messages": reviewed, "trajectory": [self.logger.record("approval", decision, calls)]}

    async def tools_node(self, state: AgentState) -> dict:
        messages = await self.executor.run(state["messages"][-1])
        return {"messages": messages, "trajectory": [self.logger.record("tools", message.text) for message in messages]}

    def stop_node(self, state: AgentState) -> dict:
        answer = f"Виконання зупинено: {stop_reason(state)}."
        # API вимагає відповідь на кожен tool call, інакше наступний запит у цьому діалозі впаде.
        skipped = [ToolMessage(answer, tool_call_id=call["id"]) for call in state["messages"][-1].tool_calls]
        return {
            "messages": [*skipped, AIMessage(answer)],
            "completed": True,
            "trajectory": [self.logger.record("stop", answer)],
        }

    def compile(self) -> CompiledStateGraph:
        graph = StateGraph(AgentState)
        graph.add_node("agent", self.agent_node)
        graph.add_node("approval", self.approval_node)
        graph.add_node("tools", self.tools_node)
        graph.add_node("stop", self.stop_node)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", route_agent, ["approval", "stop", END])
        graph.add_conditional_edges("approval", route_approval, ["tools", "agent"])
        graph.add_edge("tools", "agent")
        graph.add_edge("stop", END)
        return graph.compile(name=self.name)
