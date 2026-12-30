import pandas as pd


def completed_orders(df: pd.DataFrame, categoria: str | None = None) -> pd.DataFrame:
    filtrado = df[df["status"].astype(str).str.lower() == "concluido"].copy()
    if categoria and categoria != "Todas":
        filtrado = filtrado[filtrado["categoria"] == categoria]
    return filtrado


def resumo_metricas(df: pd.DataFrame, categoria: str | None = None) -> dict:
    concluidos = completed_orders(df, categoria)
    total_pedidos = (
        int(concluidos["pedido_id"].nunique())
        if "pedido_id" in concluidos.columns
        else int(len(concluidos))
    )
    receita_total = float(concluidos["receita"].sum()) if not concluidos.empty else 0.0
    ticket_medio = float(receita_total / total_pedidos) if total_pedidos > 0 else 0.0
    clientes_unicos = (
        int(concluidos["cliente_id"].nunique())
        if "cliente_id" in concluidos.columns
        else 0
    )

    base_status = (
        df
        if not categoria or categoria == "Todas"
        else df[df["categoria"] == categoria]
    )
    total_base = len(base_status)
    cancelados = int((base_status["status"].astype(str).str.lower() == "cancelado").sum())
    taxa_cancelamento = float((cancelados / total_base) * 100) if total_base > 0 else 0.0

    return {
        "receita_total": round(receita_total, 2),
        "total_pedidos": total_pedidos,
        "ticket_medio": round(ticket_medio, 2),
        "clientes_unicos": clientes_unicos,
        "taxa_cancelamento_pct": round(taxa_cancelamento, 2),
    }


def receita_mensal(df: pd.DataFrame, categoria: str | None = None) -> pd.DataFrame:
    concluidos = completed_orders(df, categoria)
    if concluidos.empty:
        return pd.DataFrame(columns=["ano_mes", "receita"])
    mensal = (
        concluidos.groupby("ano_mes", as_index=False)["receita"]
        .sum()
        .sort_values("ano_mes")
    )
    mensal["receita"] = mensal["receita"].round(2)
    return mensal


def top_cidades(df: pd.DataFrame, limite: int = 5) -> pd.DataFrame:
    concluidos = completed_orders(df)
    if concluidos.empty or "cidade" not in concluidos.columns:
        return pd.DataFrame(columns=["cidade", "receita"])
    cidades = (
        concluidos.groupby("cidade", as_index=False)["receita"]
        .sum()
        .sort_values("receita", ascending=False)
        .head(limite)
    )
    cidades["receita"] = cidades["receita"].round(2)
    return cidades
