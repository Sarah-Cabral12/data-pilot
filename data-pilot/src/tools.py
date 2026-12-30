import json
import pandas as pd
from src.metrics import receita_mensal, resumo_metricas, top_cidades

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_sales_summary",
            "description": (
                "Retorna receita total, numero de pedidos concluidos, ticket medio, "
                "clientes unicos e taxa de cancelamento. Use para perguntas gerais "
                "ou filtradas por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Categoria do produto ou 'Todas' para o geral.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_monthly_revenue",
            "description": (
                "Retorna a serie de receita mensal (ano_mes e receita) apenas para "
                "pedidos concluidos. Use quando o utilizador pedir evolucao por mes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "categoria": {
                        "type": "string",
                        "description": "Categoria do produto ou 'Todas' para o geral.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_cities",
            "description": (
                "Retorna as cidades com maior receita em pedidos concluidos. "
                "Use quando o utilizador perguntar quais cidades vendem mais."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limite": {
                        "type": "integer",
                        "description": "Quantidade de cidades a retornar (padrao: 5).",
                    }
                },
                "required": [],
            },
        },
    },
]


def execute_tool(name: str, arguments_json: str, df: pd.DataFrame) -> str:
    args = json.loads(arguments_json) if arguments_json else {}
    categoria = args.get("categoria")

    if name == "get_sales_summary":
        result = resumo_metricas(df, categoria=categoria)
    elif name == "get_monthly_revenue":
        mensal_df = receita_mensal(df, categoria=categoria)
        result = mensal_df.to_dict(orient="records")
    elif name == "get_top_cities":
        limite = int(args.get("limite", 5))
        cidades_df = top_cidades(df, limite=limite)
        result = cidades_df.to_dict(orient="records")
    else:
        result = {"erro": f"Ferramenta desconhecida: {name}"}

    return json.dumps(result, ensure_ascii=False)
