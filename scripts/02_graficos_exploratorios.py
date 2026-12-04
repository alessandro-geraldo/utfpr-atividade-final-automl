from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configuracao das pastas
RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "raw"
GRAFICOS = RAIZ / "resultados" / "graficos"

GRAFICOS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# Carregamento das bases
churn = pd.read_csv(
    DADOS / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

clientes = pd.read_csv(
    DADOS / "CC GENERAL.csv"
)

# Variaveis selecionadas para clusterizacao
variaveis = [
    "BALANCE",
    "PURCHASES",
    "PURCHASES_FREQUENCY",
    "CASH_ADVANCE",
    "PRC_FULL_PAYMENT"
]


def salvar(nome):
    plt.tight_layout()
    plt.savefig(
        GRAFICOS / nome,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()
    print(f"Grafico gerado: {nome}")


# ==========================================
# GRAFICO 1 - DISTRIBUICAO DO CHURN
# ==========================================

contagem = churn["Churn"].value_counts().reindex(
    ["No", "Yes"]
)

plt.figure(figsize=(8, 5))

barras = plt.bar(
    ["Nao cancelaram", "Cancelaram"],
    contagem.values,
    color=["#2e7d32", "#e67e22"]
)

for barra, valor in zip(barras, contagem.values):
    plt.text(
        barra.get_x() + barra.get_width() / 2,
        valor + 60,
        f"{valor} ({valor / len(churn):.2%})",
        ha="center"
    )

plt.ylim(0, contagem.max() * 1.15)
plt.title("Distribuicao da variavel-alvo Churn")
plt.ylabel("Quantidade de clientes")

salvar("01_churn_distribuicao.png")


# ==========================================
# GRAFICO 2 - CHURN POR CONTRATO
# ==========================================

taxas = (
    churn.assign(
        cancelou=churn["Churn"].eq("Yes").astype(int)
    )
    .groupby("Contract")["cancelou"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

plt.figure(figsize=(9, 5))

barras = plt.bar(
    taxas.index,
    taxas.values,
    color="#2874a6"
)

plt.bar_label(barras, fmt="%.2f%%", padding=4)

plt.ylim(0, 100)
plt.title("Taxa de cancelamento por tipo de contrato")
plt.xlabel("Tipo de contrato")
plt.ylabel("Taxa de cancelamento (%)")

salvar("02_churn_por_contrato.png")


# ==========================================
# GRAFICO 3 - TEMPO DE PERMANENCIA
# ==========================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=churn,
    x="Churn",
    y="tenure",
    order=["No", "Yes"]
)

plt.title("Tempo de permanencia por Churn")
plt.xlabel("Cancelamento")
plt.ylabel("Tempo de permanencia (meses)")

salvar("03_churn_tempo_permanencia.png")


# ==========================================
# GRAFICO 4 - VALORES AUSENTES
# ==========================================

ausentes = clientes.isna().sum()
ausentes = ausentes[ausentes > 0].sort_values(
    ascending=False
)

plt.figure(figsize=(9, 5))

barras = plt.bar(
    ausentes.index,
    ausentes.values,
    color="#e67e22"
)

plt.bar_label(barras, padding=4)
plt.ylim(0, ausentes.max() * 1.20)

plt.title("Valores ausentes - Base de segmentacao")
plt.ylabel("Quantidade de valores ausentes")

salvar("04_segmentacao_ausentes.png")


# ==========================================
# GRAFICO 5 - DISTRIBUICAO DAS VARIAVEIS
# ==========================================

fig, axes = plt.subplots(
    3, 2,
    figsize=(13, 12)
)

for coluna, ax in zip(variaveis, axes.flat):
    sns.histplot(
        clientes[coluna],
        bins=40,
        ax=ax,
        color="#2874a6"
    )

    ax.set_title(coluna)
    ax.set_ylabel("Frequencia")

axes.flat[-1].set_visible(False)

fig.suptitle(
    "Distribuicao das variaveis selecionadas",
    fontsize=16
)

salvar("05_segmentacao_distribuicoes.png")


# ==========================================
# GRAFICO 6 - MATRIZ DE CORRELACAO
# ==========================================

correlacao = clientes[variaveis].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlacao,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    square=True
)

plt.title("Correlacao entre variaveis de segmentacao")

salvar("06_segmentacao_correlacao.png")

print("\nTodos os graficos foram gerados.")
print(f"Pasta de destino: {GRAFICOS}")
