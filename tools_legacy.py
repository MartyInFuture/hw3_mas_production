"""Інструменти з попередніх ДЗ: калькулятор, кошторис і пошук у базі знань."""
import ast
import json
import math
import operator
from functools import cache
from pathlib import Path

import chromadb
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

PROJECT_DIR = Path(__file__).parent
KNOWLEDGE_PATH = PROJECT_DIR / "data" / "knowledge.json"
CHROMA_PATH = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "home_repair"
SEARCH_LIMIT = 3

MAX_EXPRESSION_LENGTH = 200
MAX_NUMBER = 10 ** 12
MAX_POWER = 12
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
FUNCTIONS = {"sqrt": math.sqrt, "ceil": math.ceil, "floor": math.floor, "round": round}


# ── Калькулятор ──

class CalculateInput(BaseModel):
    expressions: dict[str, str] = Field(
        min_length=1, description='Назва результату і вираз, наприклад {"ширина, мм": "3*300 + 4*18"}',
    )

    @field_validator("expressions")
    @classmethod
    def valid_length(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not 0 < len(expression.strip()) <= MAX_EXPRESSION_LENGTH for expression in value.values()):
            raise ValueError(f"Вираз має містити від 1 до {MAX_EXPRESSION_LENGTH} символів")
        return value


def checked_number(value: float) -> float:
    if type(value) not in (int, float) or not abs(value) <= MAX_NUMBER:
        raise ValueError("Недопустиме число")
    return value


def power(base: float, exponent: float) -> float:
    if abs(exponent) > MAX_POWER:
        raise ValueError("Завеликий степінь")
    return base ** exponent


def evaluate(node: ast.expr) -> float:
    """Обчислює вираз без eval(), щоб модель не могла виконати довільний код."""
    match node:
        case ast.Constant(value=value):
            return checked_number(value)
        case ast.UnaryOp(op=ast.USub(), operand=operand):
            return -evaluate(operand)
        case ast.BinOp(left=left, op=operation, right=right) if type(operation) in OPERATORS:
            return checked_number(OPERATORS[type(operation)](evaluate(left), evaluate(right)))
        case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name in FUNCTIONS:
            return checked_number(FUNCTIONS[name](*map(evaluate, args)))
        case _:
            raise ValueError("Непідтримуваний вираз")


@tool(args_schema=CalculateInput)
def calculate(expressions: dict[str, str]) -> dict[str, float]:
    """Обчислити один або кілька виразів: розміри, площу, кількість матеріалу.

    Підтримує +, -, *, /, **, дужки, sqrt, ceil, floor, round.
    """
    return {name: evaluate(ast.parse(text.strip(), mode="eval").body) for name, text in expressions.items()}


# ── Кошторис ──

class EstimateItem(BaseModel):
    name: str = Field(min_length=1, description="Матеріал, інструмент або послуга")
    quantity: float = Field(gt=0, description="Кількість для купівлі")
    unit: str = Field(default="шт", description="Одиниця, за яку вказана ціна")
    unit_price: float | None = Field(default=None, ge=0, description="Ціна за одиницю в грн; null, якщо невідома")


class EstimateInput(BaseModel):
    items: list[EstimateItem] = Field(min_length=1, description="Позиції кошторису")

    @field_validator("items")
    @classmethod
    def unique_names(cls, items: list[EstimateItem]) -> list[EstimateItem]:
        names = [item.name.casefold() for item in items]
        if len(names) != len(set(names)):
            raise ValueError("Позиції не повинні повторюватися")
        return items


def estimate_row(item: EstimateItem) -> dict:
    total = None if item.unit_price is None else round(item.quantity * item.unit_price, 2)
    return {**item.model_dump(), "total": total}


@tool(args_schema=EstimateInput)
def build_estimate(items: list[EstimateItem]) -> dict:
    """Скласти кошторис у грн. Сам рахує вартість кожної позиції та суму, окремий calculate для цього не потрібен.

    Не вигадуй ціни: для невідомої передай null, і позиція потрапить у missing_prices.
    """
    rows = [estimate_row(item) for item in items]
    return {
        "items": rows,
        "known_total": round(sum(row["total"] or 0 for row in rows), 2),
        "missing_prices": [row["name"] for row in rows if row["total"] is None],
    }


# ── База знань (RAG) ──

class SearchInput(BaseModel):
    query: str = Field(description="Питання або ключові слова, можна додати англійські терміни")

    @field_validator("query")
    @classmethod
    def valid_query(cls, value: str) -> str:
        if len(value.strip()) < 2:
            raise ValueError("Запит має містити щонайменше 2 символи")
        return value.strip()


@cache
def knowledge_collection() -> chromadb.Collection:
    documents = json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))
    collection = chromadb.PersistentClient(path=CHROMA_PATH).get_or_create_collection(COLLECTION_NAME)
    collection.upsert(ids=[f"doc-{index}" for index in range(len(documents))], documents=documents)
    return collection


@tool(args_schema=SearchInput)
def search_knowledge(query: str) -> list[dict]:
    """Знайти поради з ремонту: кріплення, свердла, матеріали, фарбування, меблі, безпека."""
    found = knowledge_collection().query(query_texts=[query], n_results=SEARCH_LIMIT)
    return [{"id": doc_id, "text": text} for doc_id, text in zip(found["ids"][0], found["documents"][0])]
