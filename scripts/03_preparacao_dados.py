from pathlib import Path
import pandas as pd
import numpy as np

# Configuracao das pastas
RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
PROCESSED = RAIZ / "data" / "processed"
METRICAS = RAIZ / "resultados" / "metricas"

PROCESSED.mkdir(parents=True, exist_ok=True)
METRICAS.mkdir(parents=True, exist_ok=True)

# ==========================================
# PARTE A - CHURN
# ==========================================

churn = pd.read_csv(
    RAW / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

churn_original = churn.shape

print("\n=== PREPARACAO DA BASE CHURN ===")
print("Dimensoes originais:", churn_original)

# Validar duplicidades
assert churn.duplicated().sum() == 0
assert churn["customerID"].is_unique

# Remover identificador
churn = churn.drop(columns=["customerID"])

# Converter TotalCharges para numerico
churn["TotalCharges"] = pd.to_numeric(
    churn["TotalCharges"],
    errors="coerce"
)

# Identificar valores ausentes
ausentes = churn["TotalCharges"].isna()

print("TotalCharges ausentes:", ausentes.sum())

# Confirmar que os ausentes possuem tenure zero
assert churn.loc[ausentes, "tenure"].eq(0).all(), (
    "Existem valores ausentes com tenure diferente de zero"
)

# Preencher somente os registros identificados
churn.loc[ausentes, "TotalCharges"] = 0.0

# Converter variavel-alvo
# No = 0
# Yes = 1

assert churn["Churn"].isin(["No", "Yes"]).all()

churn["Churn"] = churn["Churn"].map({
    "No": 0,
    "Yes": 1
}).astype(int)

# Tratar SeniorCitizen como categoria
churn["SeniorCitizen"] = churn[
    "SeniorCitizen"
].map({
    0: "No",
    1: "Yes"
})

# Validacoes finais
assert churn.shape == (7043, 20)
assert churn.isna().sum().sum() == 0
assert set(churn["Churn"].unique()) == {0, 1}

assert (
    churn["TotalCharges"] >= 0
).all()

print("Dimensoes finais:", churn.shape)
print("Valores ausentes:", churn.isna().sum().sum())

print("\nDistribuicao da variavel-alvo:")
print(churn["Churn"].value_counts())

print("\nTipos das variaveis:")
print(churn.dtypes)

# Salvar base preparada
churn.to_csv(
    PROCESSED / "churn_preparado.csv",
    index=False
)

print("\nBase Churn salva com sucesso.")


# ==========================================
# PARTE B - SEGMENTACAO
# ==========================================

clientes = pd.read_csv(
    RAW / "CC GENERAL.csv"
)

clientes_original = clientes.shape

print("\n=== PREPARACAO DA BASE SEGMENTACAO ===")
print("Dimensoes originais:", clientes_original)

# Validar duplicidades na base original
assert clientes.duplicated().sum() == 0
assert clientes["CUST_ID"].is_unique

# Selecionar variaveis do experimento
variaveis = [
    "BALANCE",
    "PURCHASES",
    "PURCHASES_FREQUENCY",
    "CASH_ADVANCE",
    "PRC_FULL_PAYMENT"
]

segmentacao = clientes[variaveis].copy()

# Validacoes finais
assert segmentacao.shape == (8950, 5)
assert segmentacao.isna().sum().sum() == 0

assert np.isfinite(
    segmentacao.to_numpy(dtype=float)
).all()

assert (segmentacao >= 0).all().all()

assert segmentacao[
    "PURCHASES_FREQUENCY"
].between(0, 1).all()

assert segmentacao[
    "PRC_FULL_PAYMENT"
].between(0, 1).all()

print("Dimensoes finais:", segmentacao.shape)
print("Valores ausentes:", segmentacao.isna().sum().sum())

print("\nVariaveis selecionadas:")
print(segmentacao.columns.tolist())

print("\nEstatisticas descritivas:")
print(segmentacao.describe().round(2).to_string())

# Salvar base preparada
segmentacao.to_csv(
    PROCESSED / "segmentacao_preparada.csv",
    index=False
)

print("\nBase de segmentacao salva com sucesso.")


# ==========================================
# RESUMO DO ETL
# ==========================================

resumo = pd.DataFrame([
    {
        "base": "Churn",
        "linhas_originais": churn_original[0],
        "colunas_originais": churn_original[1],
        "linhas_finais": churn.shape[0],
        "colunas_finais": churn.shape[1],
        "valores_ausentes_finais":
            churn.isna().sum().sum(),
        "registros_removidos":
            churn_original[0] - len(churn)
    },
    {
        "base": "Segmentacao",
        "linhas_originais": clientes_original[0],
        "colunas_originais": clientes_original[1],
        "linhas_finais": segmentacao.shape[0],
        "colunas_finais": segmentacao.shape[1],
        "valores_ausentes_finais":
            segmentacao.isna().sum().sum(),
        "registros_removidos":
            clientes_original[0] - len(segmentacao)
    }
])

resumo.to_csv(
    METRICAS / "resumo_etl.csv",
    index=False
)

print("\n=== RESUMO FINAL DO ETL ===")
print(resumo.to_string(index=False))

print("\nPreparacao dos dados concluida com sucesso.")
