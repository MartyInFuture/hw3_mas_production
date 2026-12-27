"""Та сама система у CrewAI: менеджер ієрархічного процесу делегує роботу тим самим агентам."""
import sys

from crewai import LLM, Agent, Crew, Process, Task
from crewai.hooks import ToolCallHookContext, register_before_tool_call_hook
from crewai.mcp import MCPServerStdio
from crewai.mcp.filters import create_static_tool_filter
from crewai.tools.base_tool import BaseTool, Tool
from dotenv import load_dotenv

from guardrails import TOOL_PERMISSIONS, input_guardrail, output_guardrail
from hitl import RISKY_TOOLS
from llm import MODEL_NAME
from mcp_client import SERVER_PATH
from prompts import GENERAL_PROMPT, INVENTORY_PROMPT, PROJECT_PROMPT, RESEARCHER_PROMPT
from safety import MAX_STEPS, TIMEOUT_SECONDS
from tools_legacy import build_estimate, calculate, search_knowledge

AGENT_GOALS = {
    "inventory": INVENTORY_PROMPT,
    "project": PROJECT_PROMPT,
    "researcher": RESEARCHER_PROMPT,
    "general": GENERAL_PROMPT,
}
LOCAL_TOOLS = [calculate, build_estimate, search_knowledge]

MANAGER_GOAL = """Передай запит потрібному агенту і поверни його відповідь українською.
inventory - інвентар і контакти майстрів; project - розрахунки й кошторис;
researcher - поради з ремонту; general - усе інше. Сам на запит не відповідай."""


def approve_risky_call(context: ToolCallHookContext) -> bool | None:
    """CrewAI скасовує виклик, якщо hook повертає False."""
    if context.tool_name not in RISKY_TOOLS:
        return None
    answer = context.request_human_input(f"{context.tool_name}: {context.tool_input}", "approve або reject:")
    return None if answer.strip() == "approve" else False


register_before_tool_call_hook(approve_risky_call)


def create_crew_llm() -> LLM:
    load_dotenv()
    return LLM(model=f"openrouter/{MODEL_NAME}", reasoning_effort="low")


def load_server_tools(agent: Agent, permitted: set[str]) -> list[BaseTool]:
    server = MCPServerStdio(
        command=sys.executable,
        args=[str(SERVER_PATH)],
        tool_filter=create_static_tool_filter(allowed_tool_names=sorted(permitted)),
    )
    tools = agent.get_mcp_tools([server])
    for tool in tools:
        # CrewAI додає до назви шлях сервера й обрізає її, тоді ні модель, ні hook не впізнають інструмент.
        tool.name = tool.original_tool_name
    return tools


def build_agent(name: str, llm: LLM) -> Agent:
    permitted = TOOL_PERMISSIONS[name]
    agent = Agent(
        role=name,
        goal=AGENT_GOALS[name],
        backstory="Спеціаліст команди з ремонту",
        llm=llm,
        tools=[Tool.from_langchain(tool) for tool in LOCAL_TOOLS if tool.name in permitted],
        max_iter=MAX_STEPS,
        max_execution_time=TIMEOUT_SECONDS,
    )
    if permitted - {tool.name for tool in LOCAL_TOOLS}:
        # Параметр mcps тут не підходить: коли менеджер делегує завдання, CrewAI його ігнорує.
        agent.tools = [*agent.tools, *load_server_tools(agent, permitted)]
    return agent


def build_crew(llm: LLM) -> Crew:
    manager = Agent(role="supervisor", goal=MANAGER_GOAL, backstory="Диспетчер", llm=llm, allow_delegation=True)
    task = Task(description="Запит користувача: {query}", expected_output="Відповідь на запит українською")
    return Crew(
        agents=[build_agent(name, llm) for name in AGENT_GOALS],
        tasks=[task],
        process=Process.hierarchical,
        manager_agent=manager,
        tracing=False,
    )


def ask_crew(query: str, llm: LLM) -> str:
    if reason := input_guardrail(query):
        return f"Запит заблоковано: {reason}."
    return output_guardrail(build_crew(llm).kickoff(inputs={"query": query}).raw)
