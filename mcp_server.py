"""MCP-сервер інвентарю та контактів майстрів. Запуск: python mcp_server.py (stdio)."""
import json
from pathlib import Path
from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import Field

DATA_DIR = Path(__file__).parent / "data"
ANSWER_STYLES = {
    "short": "Дай відповідь у 3-5 реченнях.",
    "detailed": "Дай розгорнуту відповідь із розділами: розрахунок, матеріали, вартість.",
}

Quantity = Annotated[int, Field(gt=0, description="Кількість, більша за нуль")]

mcp = FastMCP("repair_inventory", log_level="WARNING")


def load_records(filename: str) -> list[dict]:
    return json.loads((DATA_DIR / filename).read_text(encoding="utf-8"))


# Зміни живуть, поки працює процес сервера, тому кожен запуск починається з тих самих даних.
inventory = load_records("inventory.json")
contractors = load_records("contractors.json")


def same_text(left: str, right: str) -> bool:
    return left.strip().casefold() == right.strip().casefold()


def find_item(name: str) -> dict | None:
    return next((item for item in inventory if same_text(item["name"], name)), None)


def require_item(name: str) -> dict:
    item = find_item(name)
    if item is None:
        raise ValueError(f"Позицію «{name}» не знайдено. Точну назву дає search_inventory.")
    return item


# ── Tools ──

@mcp.tool()
def search_inventory(query: str = "") -> dict:
    """Знайти інструменти й матеріали в інвентарі. Викликай, щоб дізнатися наявність, кількість або точну назву.

    Args:
        query: Частина назви, наприклад "саморіз". Порожній рядок повертає весь інвентар.
    """
    needle = query.strip().casefold()
    return {"items": [item for item in inventory if needle in item["name"].casefold()]}


@mcp.tool()
def add_item(name: str, category: Literal["tools", "materials"], quantity: Quantity, unit: str = "шт") -> dict:
    """Додати нову позицію. Для наявної позиції використовуй update_quantity.

    Args:
        name: Назва з розміром, наприклад "Саморіз 4×30 мм".
        category: tools - інструменти, materials - матеріали та кріплення.
        quantity: Кількість.
        unit: Одиниця виміру.
    """
    if len(name.strip()) < 2:
        raise ValueError("Назва має містити щонайменше 2 символи")
    if find_item(name):
        raise ValueError(f"Позиція «{name}» вже існує")
    item = {"name": name.strip(), "category": category, "quantity": quantity, "unit": unit}
    inventory.append(item)
    return {"added": item}


@mcp.tool()
def update_quantity(name: str, quantity: Quantity) -> dict:
    """Задати нову кількість наявної позиції.

    Args:
        name: Точна назва із search_inventory.
        quantity: Нова кількість, а не різниця.
    """
    item = require_item(name)
    item["quantity"] = quantity
    return {"updated": item}


@mcp.tool()
def delete_item(name: str) -> dict:
    """Видалити позицію з інвентарю назавжди. РИЗИКОВА ДІЯ: виконується лише після підтвердження людини.

    Args:
        name: Точна назва із search_inventory.
    """
    item = require_item(name)
    inventory.remove(item)
    return {"deleted": item}


@mcp.tool()
def get_contractor(specialty: str) -> dict:
    """Знайти майстра за спеціальністю. Повертає ім'я, телефон та email.

    Args:
        specialty: Спеціальність, наприклад "електрик" або "сантехнік".
    """
    found = next((person for person in contractors if same_text(person["specialty"], specialty)), None)
    if found is None:
        available = ", ".join(person["specialty"] for person in contractors)
        raise ValueError(f"Майстра «{specialty}» немає. Доступні: {available}")
    return found


# ── Resource ──

@mcp.resource("safety://rules")
def safety_rules() -> str:
    """Правила безпеки під час ремонту."""
    return (
        "1. Перед свердлінням перевір стіну на проводку і труби.\n"
        "2. Під час свердління та різання одягай захисні окуляри.\n"
        "3. Перед заміною оснастки вимкни інструмент від живлення."
    )


# ── Prompt ──

@mcp.prompt()
def project_answer(style: str = "short") -> str:
    """Шаблон відповіді з розрахунком проєкту.

    Args:
        style: short або detailed.
    """
    style_rule = ANSWER_STYLES.get(style, ANSWER_STYLES["short"])
    return f"{style_rule} Числа бери лише з результатів інструментів. Додай доречне правило безпеки."


if __name__ == "__main__":
    mcp.run(transport="stdio")
