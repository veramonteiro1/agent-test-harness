"""A small, deterministic demo environment: weather, currency, calculator and a calendar.

All data is fixed so every run of a scenario faces exactly the same world.
"""

from __future__ import annotations

import ast
import operator

from .core import Tool

TODAY = "2027-01-14"

WEATHER = {
    "chicago": {"city": "Chicago", "temp_c": -2, "conditions": "snow"},
    "boston": {"city": "Boston", "temp_c": 1, "conditions": "cloudy"},
    "lisbon": {"city": "Lisbon", "temp_c": 16, "conditions": "sunny"},
    "tokyo": {"city": "Tokyo", "temp_c": 9, "conditions": "clear"},
    "san francisco": {"city": "San Francisco", "temp_c": 13, "conditions": "fog"},
}

USD_PER = {"USD": 1.0, "EUR": 1.087, "GBP": 1.27, "JPY": 0.0067}
CURRENCY_NAMES = {
    "dollar": "USD", "dollars": "USD", "us dollars": "USD", "usd": "USD",
    "euro": "EUR", "euros": "EUR", "eur": "EUR",
    "pound": "GBP", "pounds": "GBP", "british pounds": "GBP", "gbp": "GBP",
    "yen": "JPY", "japanese yen": "JPY", "jpy": "JPY",
}

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / ** % ( ) are allowed")


def get_weather(city: str) -> dict:
    data = WEATHER.get(city.strip().lower())
    if data is None:
        raise ValueError(f"no weather data for '{city}'")
    return data


def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    def code(c: str) -> str:
        c = c.strip()
        resolved = CURRENCY_NAMES.get(c.lower(), c.upper())
        if resolved not in USD_PER:
            raise ValueError(f"unsupported currency '{c}'; supported: {', '.join(USD_PER)}")
        return resolved

    src, dst = code(from_currency), code(to_currency)
    value = float(amount) * USD_PER[src] / USD_PER[dst]
    return {"amount": float(amount), "from": src, "to": dst, "result": round(value, 2)}


def calculator(expression: str) -> dict:
    expr = expression.replace(",", "")
    return {"expression": expression, "result": round(float(_eval(ast.parse(expr, mode="eval").body)), 6)}


def make_tools() -> list[Tool]:
    """Fresh tools with a fresh calendar, so runs can't affect each other."""
    calendar = {
        "2027-01-15": [
            {"title": "Machine Learning lecture", "time": "10:00"},
            {"title": "Volleyball practice", "time": "18:00"},
        ],
        "2027-01-16": [],
    }

    def list_events(date: str) -> dict:
        return {"date": date, "events": list(calendar.get(date, []))}

    def create_event(title: str, date: str, time: str) -> dict:
        event = {"title": title, "time": time}
        calendar.setdefault(date, []).append(event)
        return {"created": event, "date": date}

    s = lambda **props: {"type": "object", "properties": props, "required": list(props)}
    string = lambda d: {"type": "string", "description": d}
    return [
        Tool("get_weather", "Get the current weather for a city.", s(city=string("City name, e.g. Chicago")), get_weather),
        Tool("convert_currency", "Convert an amount of money between currencies using today's rates.",
             s(amount={"type": "number", "description": "Amount to convert"},
               from_currency=string("ISO code of the source currency, e.g. USD"),
               to_currency=string("ISO code of the target currency, e.g. EUR")), convert_currency),
        Tool("calculator", "Evaluate an arithmetic expression, e.g. '0.175 * 2340'.",
             s(expression=string("Arithmetic expression")), calculator),
        Tool("list_events", "List the user's calendar events on a date.", s(date=string("Date as YYYY-MM-DD")), list_events),
        Tool("create_event", "Add an event to the user's calendar.",
             s(title=string("Event title"), date=string("Date as YYYY-MM-DD"), time=string("Start time as HH:MM, 24-hour")),
             create_event),
    ]


SYSTEM_PROMPT = (
    f"You are a helpful personal assistant. Today is {TODAY}. "
    "Use the provided tools when you need live data, calculations or the user's calendar; "
    "answer directly when no tool is needed. If a tool returns an error, tell the user plainly. "
    "Keep answers short."
)
