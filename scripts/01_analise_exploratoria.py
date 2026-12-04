from pathlib import Path
import pandas as pd

# Configuracao das pastas
RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "raw"
RESULTADOS = RAIZ / "resultados" / "metricas"

RESULTADOS.mkdir(parents=True, exist_ok=True)

# Carregamento das bases
churn = pd.read_csv(
    DADOS / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

clientes = pd.read_csv(
    DADOS / "CC GENERAL.csv"
)


def analisar_base(df, nome, identificador):

    print("\n" + "=" * 65)
    print(f"ANALISE EXPLORATORIA - {nome.upper()}")
    print("=" * 65)

    print("\nQuantidade de linhas:", df.shape[0])
    print("Quantidade de colunas:", df.shape[1])

    print("\n--- TIPOS DE VARIAVEIS ---")
    print(df.dtypes)

    print("\n--- QUANTIDADE POR TIPO ---")
    print(df.dtypes.value_counts())

    # Identificacao de valores ausentes e vazios
    nulos = df.isna().sum()

    vazios = df.apply(
        lambda coluna: coluna.map(
            lambda valor: isinstance(valor, str)
            and valor.strip() == ""
        ).sum()
    )

    qualidade = pd.DataFrame({
        "tipo": df.dtypes.astype(str),
        "valores_nulos": nulos,
        "textos_vazios": vazios,
        "percentual_ausente": (
            (nulos + vazios) / len(df) * 100
        ).round(2),
        "valores_unicos": df.nunique()
    })

    print("\n--- QUALIDADE DOS DADOS ---")
    print(qualidade.to_string())

    print("\n--- DUPLICIDADES ---")
    print("Linhas duplicadas:", df.duplicated().sum())
    print(
        "Identificadores duplicados:",
        df[identificador].duplicated().sum()
    )

    print("\n--- ESTATISTICAS DESCRITIVAS ---")
    estatisticas = df.describe(include="all").T
    print(estatisticas.to_string())

    # Verificacao inicial de valores negativos
    numericas = df.select_dtypes(include="number")

    print("\n--- VALORES NUMERICOS NEGATIVOS ---")
    negativos = (numericas < 0).sum()
    print(negativos)

    # Exportacao dos resultados
    qualidade.to_csv(
        RESULTADOS / f"{nome}_qualidade.csv"
    )

    estatisticas.to_csv(
        RESULTADOS / f"{nome}_estatisticas.csv"
    )

    negativos.to_csv(
        RESULTADOS / f"{nome}_valores_negativos.csv",
        header=["quantidade"]
    )


# Executar analise das duas bases
analisar_base(churn, "churn", "customerID")
analisar_base(clientes, "segmentacao", "CUST_ID")

# Verificar distribuicao da variavel-alvo
print("\n" + "=" * 65)
print("DISTRIBUICAO DA VARIAVEL-ALVO CHURN")
print("=" * 65)

distribuicao = pd.DataFrame({
    "quantidade": churn["Churn"].value_counts(dropna=False),
    "percentual": (
        churn["Churn"].value_counts(
            normalize=True, dropna=False
        ) * 100
    ).round(2)
})

print(distribuicao)

distribuicao.to_csv(
    RESULTADOS / "churn_distribuicao_alvo.csv"
)

# Verificar conversao de TotalCharges
total_convertido = pd.to_numeric(
    churn["TotalCharges"],
    errors="coerce"
)

print("\n--- VERIFICACAO DE TOTALCHARGES ---")
print("Tipo original:", churn["TotalCharges"].dtype)
print(
    "Ausentes apos conversao numerica:",
    total_convertido.isna().sum()
)

print("\nAnalise exploratoria concluida.")
print(f"Resultados salvos em: {RESULTADOS}")
