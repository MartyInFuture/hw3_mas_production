"""Мультиагентна система: input_guard -> supervisor -> агенти -> output_guard."""
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, Field

from guardrails import RateLimiter, input_guardrail, output_guardrail, tool_guardrail
from mcp_client import InventoryServer, connect_inventory_server
from plan_execute import PlanExecuteAgent, structured_model
from prompts import (
    GENERAL_PROMPT,
    HANDOFF_RULE,
    INVENTORY_PROMPT,
    PROJECT_PROMPT,
    RESEARCHER_PROMPT,
    SUPERVISOR_PROMPT,
)
from react_agent import ReactAgent
from safety import current_turn, run_agent
from state import AgentState, new_state
from tools_legacy import build_estimate, calculate, search_knowledge
from trajectory_logger import TrajectoryLogger

DB_PATH = Path(__file__).parent / "agent_state.db"

AgentName = Literal["inventory", "project", "researcher", "general"]


class MASState(AgentState):
    current_agent: str
    pending_agents: list[AgentName]


class RouteDecision(BaseModel):
    action: AgentName = Field(description="Агент, який має обробити запит")
    handoff_to: AgentName | None = Field(default=None, description="Другий агент, якщо запит потребує двох")
    reasoning: str = Field(description="Коротке пояснення вибору")


def route_input(state: MASState) -> str:
    return END if state["completed"] else "supervisor"


def route_next_agent(state: MASState) -> str:
    return state["pending_agents"][0] if state["pending_agents"] else "output_guard"


class RepairMAS:
    def __init__(self, llm: BaseChatModel, agents: dict[AgentName, CompiledStateGraph]):
        self.router = structured_model(llm, RouteDecision)
        self.agents = agents
        self.rate_limiter = RateLimiter()

    def input_guard_node(self, state: MASState, config: RunnableConfig) -> dict:
        request = state["messages"][-1]
        reason = input_guardrail(request.text)
        if not self.rate_limiter.allow(config["configurable"]["thread_id"]):
            reason = "забагато запитів, спробуй за хвилину"
        if reason is None:
            return {}
        answer = f"Запит заблоковано: {reason}."
        # Той самий id замінює текст атаки, щоб модель не побачила його в історії діалогу.
        hidden_request = HumanMessage("[запит заблоковано]", id=request.id)
        return {
            "messages": [hidden_request, AIMessage(answer)],
            "current_agent": "input_guard",
            "completed": True,
            "trajectory": [TrajectoryLogger("input_guard").record("input_guard", answer)],
        }

    async def supervisor_node(self, state: MASState) -> dict:
        decision = await self.router.ainvoke([SystemMessage(SUPERVISOR_PROMPT), *state["messages"]])
        agents = [decision.action]
        if decision.handoff_to not in (None, decision.action):
            agents.append(decision.handoff_to)
        return {
            "current_agent": "supervisor",
            "pending_agents": agents,
            "trajectory": [TrajectoryLogger("supervisor").record("supervisor", decision.model_dump_json())],
        }

    def agent_node(self, name: AgentName) -> Callable[[MASState], Awaitable[dict]]:
        async def node(state: MASState) -> dict:
            result = await run_agent(self.agents[name], state["messages"])
            return {
                **result,
                "messages": result["messages"][-1:],  # чернетки та виклики tools лишаються всередині агента
                "current_agent": name,
                "pending_agents": state["pending_agents"][1:],
            }
        return node

    def output_guard_node(self, state: MASState) -> dict:
        answers = [message for message in current_turn(state["messages"]) if isinstance(message, AIMessage)]
        return {"messages": [AIMessage(output_guardrail(answer.text), id=answer.id) for answer in answers]}

    def compile(self, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
        graph = StateGraph(MASState)
        graph.add_node("input_guard", self.input_guard_node)
        graph.add_node("supervisor", self.supervisor_node)
        graph.add_node("output_guard", self.output_guard_node)
        graph.add_edge(START, "input_guard")
        graph.add_conditional_edges("input_guard", route_input, ["supervisor", END])
        graph.add_conditional_edges("supervisor", route_next_agent, list(self.agents))
        for name in self.agents:
            graph.add_node(name, self.agent_node(name))
            graph.add_conditional_edges(name, route_next_agent, [*self.agents, "output_guard"])
        graph.add_edge("output_guard", END)
        return graph.compile(checkpointer=checkpointer)


def allowed_tools(agent_name: AgentName, tools: list[BaseTool]) -> list[BaseTool]:
    return [tool for tool in tools if tool_guardrail(agent_name, tool.name)]


def build_agents(llm: BaseChatModel, server: InventoryServer) -> dict[AgentName, CompiledStateGraph]:
    tools = [*server.tools, calculate, build_estimate, search_knowledge]
    project_prompt = f"{PROJECT_PROMPT}\n{server.answer_template}\nПравила безпеки:\n{server.safety_rules}"
    agents = [
        ReactAgent("inventory", llm, allowed_tools("inventory", tools), INVENTORY_PROMPT + HANDOFF_RULE),
        PlanExecuteAgent("project", llm, allowed_tools("project", tools), project_prompt),
        ReactAgent("researcher", llm, allowed_tools("researcher", tools), RESEARCHER_PROMPT + HANDOFF_RULE),
        ReactAgent("general", llm, allowed_tools("general", tools), GENERAL_PROMPT),
    ]
    return {agent.name: agent.compile() for agent in agents}


@asynccontextmanager
async def open_mas(llm: BaseChatModel) -> AsyncIterator[CompiledStateGraph]:
    async with connect_inventory_server() as server, AsyncSqliteSaver.from_conn_string(str(DB_PATH)) as saver:
        yield RepairMAS(llm, build_agents(llm, server)).compile(saver)


def thread_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


async def ask(app: CompiledStateGraph, query: str, thread_id: str) -> dict:
    return await app.ainvoke(new_state([HumanMessage(query)]), thread_config(thread_id))


async def resume(app: CompiledStateGraph, decision: dict, thread_id: str) -> dict:
    return await app.ainvoke(Command(resume=decision), thread_config(thread_id))


def pending_approval(state: dict) -> dict | None:
    interrupts = state.get("__interrupt__")
    return interrupts[0].value if interrupts else None


def final_answer(state: dict) -> str:
    answers = [message.text for message in current_turn(state["messages"]) if isinstance(message, AIMessage)]
    return "\n\n".join(answers)
