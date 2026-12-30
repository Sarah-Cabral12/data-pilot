import pandas as pd
import plotly.express as px
import streamlit as st
from src.llm_chat import ask_data_pilot
from src.metrics import receita_mensal, resumo_metricas, top_cidades
from src.prepare_data import CLEAN_PATH, RAW_PATH, prepare_sales_data

st.set_page_config(page_title="Data Pilot", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    if CLEAN_PATH.exists():
        return pd.read_csv(CLEAN_PATH, sep=";", decimal=",")
    if RAW_PATH.exists():
        return prepare_sales_data(RAW_PATH, CLEAN_PATH)
    return pd.DataFrame(columns=["data", "ano_mes", "status", "categoria", "receita"])


df = load_data()
menu = st.sidebar.radio("Menu", ["Painel de Vendas", "Conversa com os Dados"])

if df.empty:
    st.warning("Coloca o ficheiro sales.csv em data/sales.csv e recarrega a pagina.")
    st.stop()

categorias = ["Todas"] + sorted(df["categoria"].dropna().astype(str).unique().tolist())

if menu == "Painel de Vendas":
    st.title("Data Pilot - Painel de Vendas")
    categoria_sel = st.selectbox("Filtrar por categoria", categorias)

    metrics = resumo_metricas(df, categoria=categoria_sel)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Receita Total", f"R$ {metrics['receita_total']:,.2f}")
    c2.metric("Pedidos Concluidos", metrics["total_pedidos"])
    c3.metric("Ticket Medio", f"R$ {metrics['ticket_medio']:,.2f}")
    c4.metric("Taxa de Cancelamento", f"{metrics['taxa_cancelamento_pct']:.2f}%")

    mensal_df = receita_mensal(df, categoria=categoria_sel)
    if not mensal_df.empty:
        fig = px.bar(
            mensal_df,
            x="ano_mes",
            y="receita",
            title="Receita Mensal (Pedidos Concluidos)",
        )
        fig.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=mensal_df["ano_mes"].astype(str).tolist(),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Sem pedidos concluidos para o filtro selecionado.")

    cidades_df = top_cidades(df, limite=5)
    if not cidades_df.empty:
        fig_city = px.bar(
            cidades_df,
            x="cidade",
            y="receita",
            title="Top 5 Cidades por Receita",
        )
        st.plotly_chart(fig_city, use_container_width=True)
else:
    st.title("Data Pilot - Conversa com os Dados")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    pergunta = st.chat_input("Pergunta sobre receitas, pedidos, ticket medio ou cidades...")
    if pergunta:
        st.session_state.chat_history.append({"role": "user", "content": pergunta})
        with st.chat_message("user"):
            st.markdown(pergunta)

        with st.chat_message("assistant"):
            with st.spinner("A consultar metricas..."):
                resposta = ask_data_pilot(st.session_state.chat_history, df)
            st.markdown(resposta["content"])

        assistant_message = {"role": "assistant", "content": resposta["content"]}
        if "reasoning_details" in resposta:
            assistant_message["reasoning_details"] = resposta["reasoning_details"]
        st.session_state.chat_history.append(assistant_message)
