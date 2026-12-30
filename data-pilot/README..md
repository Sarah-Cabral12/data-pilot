# Data Pilot

Painel de vendas em Python com Streamlit e Plotly, combinado com um chat que utiliza chamada de ferramentas (*tool calling*) via OpenRouter. O Python calcula todas as metricas sobre pedidos concluidos e a IA apenas explica.

## Estrutura
- `data/sales.csv`: base de exemplo (substitua pela base do desafio, se necessario).
- `src/prepare_data.py`: limpeza, padronizacao e exportacao com separador `;` e decimal `,`.
- `src/metrics.py`: metricas puras (`resumo_metricas`, `receita_mensal`, `top_cidades`).
- `src/tools.py`: declaracao e execucao das ferramentas para o OpenRouter.
- `src/llm_chat.py`: integracao com a API do OpenRouter.
- `app.py`: aplicacao Streamlit com os dois menus.

## Como executar
1. Instale as dependencias: `pip install -r requirements.txt`
2. Copie `.env.example` para `.env` e preencha `OPENROUTER_API_KEY`.
3. Gere a base limpa: `python src/prepare_data.py`
4. Inicie a aplicacao: `streamlit run app.py`

## Melhoria incluida
- Ferramenta e grafico de **Top 5 cidades por receita** (`get_top_cities` / `top_cidades`).
- Reasoning do OpenRouter habilitado, com os metadados preservados entre chamadas sem exibi-los no chat.
