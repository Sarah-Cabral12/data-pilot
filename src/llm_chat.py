import json
import os
import re
from typing import Any

import requests
import pandas as pd
from dotenv import load_dotenv
from src.tools import TOOLS_SCHEMA, execute_tool

load_dotenv()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

SYSTEM_PROMPT = (
    "Es um assistente analitico do Data Pilot. "
    "Regra absoluta: o Python calcula e tu apenas explicas. "
    "Nunca inventes numeros nem facas contas mentais; usa sempre as ferramentas "
    "disponiveis para obter metricas de pedidos concluidos."
)


def _assistant_response(message: dict[str, Any], fallback: str) -> dict[str, Any]:
    result = {"content": message.get("content") or fallback}
    if "reasoning_details" in message:
        result["reasoning_details"] = message["reasoning_details"]
    return result


def _format_money(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _format_tool_results(tool_results: list[tuple[str, str]]) -> str:
    sections = []
    for tool_name, serialized_result in tool_results:
        result = json.loads(serialized_result)
        if tool_name == "get_sales_summary" and isinstance(result, dict):
            labels = {
                "receita_total": "Receita total",
                "total_pedidos": "Pedidos concluídos",
                "ticket_medio": "Ticket médio",
                "clientes_unicos": "Clientes únicos",
                "taxa_cancelamento_pct": "Taxa de cancelamento",
            }
            lines = []
            for name, label in labels.items():
                if name not in result:
                    continue
                value = result[name]
                if name in {"receita_total", "ticket_medio"}:
                    value = _format_money(value)
                elif name == "taxa_cancelamento_pct":
                    value = f"{value:.2f}%"
                lines.append(f"- **{label}:** {value}")
            sections.append("**Resumo das vendas**\n" + "\n".join(lines))
        elif tool_name == "get_monthly_revenue" and isinstance(result, list):
            lines = [
                f"- **{row['ano_mes']}:** {_format_money(row['receita'])}"
                for row in result
            ]
            sections.append("**Receita mensal**\n" + "\n".join(lines))
        elif tool_name == "get_top_cities" and isinstance(result, list):
            lines = [
                f"{index}. **{row['cidade']}** — {_format_money(row['receita'])}"
                for index, row in enumerate(result, start=1)
            ]
            sections.append("**Top cidades por receita**\n" + "\n".join(lines))
        else:
            sections.append(
                f"**Resultado de {tool_name}:**\n"
                f"```json\n{json.dumps(result, ensure_ascii=False, indent=2)}\n```"
            )

    return (
        "O modelo não devolveu uma resposta formatada. Seguem os resultados calculados:\n\n"
        + "\n\n".join(sections)
    )


def _parse_text_tool_call(content: str) -> tuple[str, str] | None:
    match = re.search(r"<tool_call>(.*?)</tool_call>", content, re.DOTALL)
    if not match:
        return None

    body = match.group(1).strip()
    function_match = re.search(
        r"(?:^|<function=)([A-Za-z_][A-Za-z0-9_]*)",
        body,
    )
    if not function_match:
        return None

    tool_name = function_match.group(1)
    schemas = {
        tool["function"]["name"]: tool["function"]["parameters"]["properties"]
        for tool in TOOLS_SCHEMA
    }
    properties = schemas.get(tool_name)
    if properties is None:
        return None

    arguments: dict[str, Any] = {}
    patterns = (
        r"<arg_key>\s*([A-Za-z_][A-Za-z0-9_]*)\s*:\s*([^<]+)</arg_value>",
        r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>\s*([^<]+)</parameter>",
    )
    for pattern in patterns:
        for key, raw_value in re.findall(pattern, body):
            property_schema = properties.get(key)
            if property_schema is None:
                return None
            value = raw_value.strip()
            if property_schema["type"] == "integer":
                try:
                    arguments[key] = int(value)
                except ValueError:
                    return None
            else:
                arguments[key] = value

    return tool_name, json.dumps(arguments)


def ask_data_pilot(messages: list[dict], df: pd.DataFrame) -> dict[str, Any]:
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    model = os.getenv("OPENROUTER_MODEL", "openrouter/free").strip()

    if not api_key:
        return {
            "content": "Configura a variavel OPENROUTER_API_KEY no ficheiro .env antes de usar o chat."
        }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    conversation = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    tool_results = []
    for _ in range(3):
        payload = {
            "model": model,
            "messages": conversation,
            "tools": TOOLS_SCHEMA,
            "tool_choice": "auto",
            "reasoning": {"enabled": True},
        }
        try:
            resp = requests.post(
                OPENROUTER_URL,
                headers=headers,
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
        except requests.RequestException:
            if tool_results:
                return {"content": _format_tool_results(tool_results)}
            return {
                "content": "Não consegui consultar o OpenRouter. Verifique a conexão e a chave da API e tente novamente."
            }

        assistant_msg = resp.json()["choices"][0]["message"]
        tool_calls = assistant_msg.get("tool_calls") or []

        if not tool_calls:
            content = assistant_msg.get("content") or ""
            text_tool_call = _parse_text_tool_call(content)
            if text_tool_call:
                tool_name, arguments_json = text_tool_call
                tool_result = execute_tool(tool_name, arguments_json, df)
                tool_results.append((tool_name, tool_result))
                return {"content": _format_tool_results(tool_results)}
            if "<tool_call" in content or "<function=" in content:
                return {
                    "content": "O modelo enviou uma chamada de ferramenta inválida. Tente fazer a pergunta novamente."
                }
            fallback = (
                _format_tool_results(tool_results)
                if tool_results
                else "Nao foi possivel gerar uma resposta."
            )
            return _assistant_response(assistant_msg, fallback)

        conversation.append(assistant_msg)
        for call in tool_calls:
            fn_name = call["function"]["name"]
            fn_args = call["function"].get("arguments", "{}")
            tool_result = execute_tool(fn_name, fn_args, df)
            tool_results.append((fn_name, tool_result))
            conversation.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": tool_result,
                }
            )

    return {"content": _format_tool_results(tool_results)}
