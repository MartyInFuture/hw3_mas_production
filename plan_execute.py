import json
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from safety import MAX_STEPS
from state import AgentState
from tool_executor import ToolExecutor
from trajectory_logger import TrajectoryLogger

MAX_PLAN_STEPS = 6
STRUCTURED_OUTPUT_ATTEMPTS = 2

PLANNER_PROMPT = """Склади короткий план: один крок - один виклик інструмента зі списку tools.
Починай крок з назви інструмента, наприклад "calculate: площа стіни". Кошторис складай окремим кроком.
Не плануй фізичних дій і фінальної відповіді."""

EXECUTOR_PROMPT = """Виконай лише поточний крок step за допомогою інструмента.
Числа бери із запиту та попередніх результатів, не вигадуй їх."""

REPLANNER_PROMPT = """Оціни результати виконаних кроків:
continue - решта плану актуальна;
replan - решту треба замінити на updated_steps, бо крок не вдався або план неповний.
Не повторюй успішні кроки і збережи все, що просив користувач."""

ANSWER_PROMPT = """Сформулюй відповідь користувачу за результатами кроків.
Дотримуйся шаблону відповіді з інструкцій. Познач припущення і скажи, чого не вдалося зробити."""


class Plan(BaseModel):
    goal: str = Field(description="Ціль користувача одним реченням")
    steps: list[str] = Field(min_length=1, max_length=MAX_PLAN_STEPS, description="Кроки у порядку виконання")


class ReplanDecision(BaseModel):
    action: Literal["continue", "replan"] = Field(description="Що робити з рештою плану")
    updated_steps: list[str] = Field(
        default_factory=list, max_length=MAX_PLAN_STEPS, description="Нові майбутні кроки, лише для replan",
    )


def structured_model(llm: BaseChatModel, schema: type[BaseModel]) -> Runnable:
    model = llm.with_structured_output(schema, method="function_calling")
    return model.with_retry(stop_after_attempt=STRUCTURED_OUTPUT_ATTEMPTS)


def remaining_steps(state: AgentState) -> list[str]:
    return state["plan"][state["current_step"]:]


def apply_decision(state: AgentState, decision: ReplanDecision) -> dict:
    """План завершується, лише коли кроків не лишилося: модель не може пропустити решту достроково."""
    remaining = remaining_steps(state)
    if decision.action == "replan" and decision.updated_steps:
        remaining = decision.updated_steps
    limit_reached = state["step_count"] >= MAX_STEPS
    return {
        "plan": [*state["plan"][:state["current_step"]], *remaining],
        "completed": not remaining or limit_reached,
    }


def route_replanner(state: AgentState) -> str:
    return "answer" if state["completed"] else "executor"


class PlanExecuteAgent:
    """Спочатку складає план, потім виконує його по кроку і після кожного кроку переглядає решту."""

    def __init__(self, name: str, llm: BaseChatModel, tools: list[BaseTool], domain_prompt: str):
        self.name = name
        self.llm = llm
        self.planner = structured_model(llm, Plan)
        self.step_model = llm.bind_tools(tools)
        self.replanner = structured_model(llm, ReplanDecision)
        self.executor = ToolExecutor(name, tools)
        self.tool_descriptions = {tool.name: tool.description for tool in tools}
        self.domain_prompt = domain_prompt
        self.logger = TrajectoryLogger(name)

    def build_prompt(self, role: str, state: AgentState, **context) -> list[AnyMessage]:
        context["results"] = state["results"]
        return [
            SystemMessage(f"{self.domain_prompt}\n{role}"),
            *state["messages"],
            HumanMessage(json.dumps(context, ensure_ascii=False)),
        ]

    async def planner_node(self, state: AgentState) -> dict:
        plan = await self.planner.ainvoke(self.build_prompt(PLANNER_PROMPT, state, tools=self.tool_descriptions))
        return {"plan": plan.steps, "trajectory": [self.logger.record("planner", plan.model_dump_json())]}

    async def executor_node(self, state: AgentState) -> dict:
        step = state["plan"][state["current_step"]]
        response = await self.step_model.ainvoke(self.build_prompt(EXECUTOR_PROMPT, state, step=step))
        result = await self.run_tools(response) if response.tool_calls else response.text
        return {
            "results": [*state["results"], f"{step} => {result}"],
            "current_step": state["current_step"] + 1,
            "step_count": state["step_count"] + 1,
            "trajectory": [self.logger.record("executor", result, response.tool_calls)],
        }

    async def run_tools(self, response: AIMessage) -> str:
        return "\n".join(message.text for message in await self.executor.run(response))

    async def replanner_node(self, state: AgentState) -> dict:
        prompt = self.build_prompt(
            REPLANNER_PROMPT, state, remaining=remaining_steps(state), tools=self.tool_descriptions,
        )
        decision = await self.replanner.ainvoke(prompt)
        return {
            **apply_decision(state, decision),
            "trajectory": [self.logger.record("replanner", decision.model_dump_json())],
        }

    async def answer_node(self, state: AgentState) -> dict:
        response = await self.llm.ainvoke(self.build_prompt(ANSWER_PROMPT, state, not_done=remaining_steps(state)))
        return {"messages": [AIMessage(response.text)], "trajectory": [self.logger.record("answer", response.text)]}

    def compile(self) -> CompiledStateGraph:
        graph = StateGraph(AgentState)
        graph.add_node("planner", self.planner_node)
        graph.add_node("executor", self.executor_node)
        graph.add_node("replanner", self.replanner_node)
        graph.add_node("answer", self.answer_node)
        graph.add_edge(START, "planner")
        graph.add_edge("planner", "executor")
        graph.add_edge("executor", "replanner")
        graph.add_conditional_edges("replanner", route_replanner, ["executor", "answer"])
        graph.add_edge("answer", END)
        return graph.compile(name=self.name)
