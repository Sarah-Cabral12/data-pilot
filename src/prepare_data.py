from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/sales.csv")
CLEAN_PATH = Path("data/sales_clean.csv")


def prepare_sales_data(raw_path: Path = RAW_PATH, clean_path: Path = CLEAN_PATH) -> pd.DataFrame:
    df = pd.read_csv(raw_path)

    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df = df.drop_duplicates()

    df["quantidade"] = pd.to_numeric(df["quantidade"], errors="coerce").fillna(0)
    df["preco_unitario"] = pd.to_numeric(df["preco_unitario"], errors="coerce").fillna(0)
    df["receita"] = df["quantidade"] * df["preco_unitario"]

    df = df.dropna(subset=["data"])
    df["ano_mes"] = df["data"].dt.to_period("M").astype(str)

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(clean_path, sep=";", decimal=",", index=False)

    return pd.read_csv(clean_path, sep=";", decimal=",")


if __name__ == "__main__":
    df_clean = prepare_sales_data()
    print(f"Base limpa salva com {len(df_clean)} linhas.")
