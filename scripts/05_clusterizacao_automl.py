from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

from pycaret.clustering import ClusteringExperiment

from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)

from sklearn.decomposition import PCA

# ==========================================
# CONFIGURACAO
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "processed"
METRICAS = RAIZ / "resultados" / "metricas"
GRAFICOS = RAIZ / "resultados" / "graficos"

METRICAS.mkdir(parents=True, exist_ok=True)
GRAFICOS.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ==========================================
# CARREGAMENTO DOS DADOS
# ==========================================

df = pd.read_csv(
    DADOS / "segmentacao_preparada.csv"
)

assert df.shape == (8950, 5)
assert df.isna().sum().sum() == 0

variaveis = df.columns.tolist()

print("\n=== CLUSTERIZACAO COM AUTOML ===")
print("Dimensoes:", df.shape)
print("Variaveis:", variaveis)

# ==========================================
# CONFIGURACAO DO PYCARET
# ==========================================

exp = ClusteringExperiment()

exp.setup(
    data=df,
    normalize=True,
    normalize_method="zscore",
    transformation=False,
    remove_outliers=False,
    remove_multicollinearity=False,
    pca=False,
    session_id=42,
    n_jobs=2,
    html=False,
    verbose=False
)

print("\nConfiguracao do PyCaret concluida.")

# Dados padronizados pelo PyCaret
X = exp.get_config("X_transformed")

assert X.shape == df.shape
assert X.index.equals(df.index)
assert np.isfinite(X.to_numpy()).all()

print("\nMedias apos padronizacao:")
print(X.mean().round(6))

print("\nDesvios-padrao apos padronizacao:")
print(X.std(ddof=0).round(6))

# ==========================================
# PCA SOMENTE PARA VISUALIZACAO
# ==========================================

pca = PCA(n_components=2)

coordenadas = pca.fit_transform(X)

variancia = pca.explained_variance_ratio_

print("\nVariancia explicada pelo PCA:")
print("PC1:", variancia[0])
print("PC2:", variancia[1])
print("Total:", variancia.sum())

# ==========================================
# TREINAMENTO E AVALIACAO
# ==========================================

resultados = []

for k in [4, 6]:

    print("\n" + "=" * 60)
    print(f"TREINANDO K-MEANS COM K = {k}")
    print("=" * 60)

    modelo = exp.create_model(
        "kmeans",
        num_clusters=k,
        n_init=20,
        max_iter=300,
        verbose=False
    )

    metricas_pycaret = exp.pull().copy()

    metricas_pycaret.to_csv(
        METRICAS / f"kmeans_k{k}_pycaret.csv",
        index=False
    )

    print("\nMetricas do PyCaret:")
    print(metricas_pycaret.to_string())

    rotulos = modelo.labels_

    assert len(rotulos) == len(df)
    assert len(np.unique(rotulos)) == k

    # Metricas calculadas nos dados padronizados
    metricas = {
        "k": k,
        "silhouette": silhouette_score(X, rotulos),
        "calinski_harabasz": calinski_harabasz_score(
            X, rotulos
        ),
        "davies_bouldin": davies_bouldin_score(
            X, rotulos
        ),
        "inercia": modelo.inertia_
    }

    resultados.append(metricas)

    print("\nMetricas de avaliacao:")

    for nome, valor in metricas.items():
        print(f"{nome}: {valor}")

    # ======================================
    # PERFIL DOS CLUSTERS
    # ======================================

    agrupados = df.copy()
    agrupados["Cluster"] = rotulos

    grupos = agrupados.groupby("Cluster")

    perfil = grupos[variaveis].mean()

    perfil.insert(
        0,
        "quantidade",
        grupos.size()
    )

    perfil.insert(
        1,
        "percentual",
        grupos.size() / len(df) * 100
    )

    perfil.to_csv(
        METRICAS / f"kmeans_k{k}_perfil.csv"
    )

    medianas = grupos[variaveis].median()

    medianas.to_csv(
        METRICAS / f"kmeans_k{k}_medianas.csv"
    )

    print("\nPerfil dos clusters:")
    print(perfil.round(2).to_string())

    # ======================================
    # GRAFICO DOS CLUSTERS - PCA
    # ======================================

    plt.figure(figsize=(10, 7))

    sns.scatterplot(
        x=coordenadas[:, 0],
        y=coordenadas[:, 1],
        hue=rotulos.astype(str),
        palette="tab10",
        alpha=0.55,
        s=20
    )

    plt.title(f"K-Means - Visualizacao PCA - K = {k}")
    plt.xlabel(f"PC1 ({variancia[0]:.1%})")
    plt.ylabel(f"PC2 ({variancia[1]:.1%})")
    plt.legend(title="Cluster")

    plt.tight_layout()

    plt.savefig(
        GRAFICOS / f"kmeans_k{k}_pca.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # ======================================
    # DISTRIBUICAO DOS CLIENTES POR CLUSTER
    # ======================================

    plt.figure(figsize=(9, 5))

    barras = plt.bar(
        perfil.index.astype(str),
        perfil["quantidade"]
    )

    plt.bar_label(barras, padding=3)

    plt.ylim(
        0,
        perfil["quantidade"].max() * 1.15
    )

    plt.title(f"Quantidade de clientes - K = {k}")
    plt.xlabel("Cluster")
    plt.ylabel("Quantidade")

    plt.tight_layout()

    plt.savefig(
        GRAFICOS / f"kmeans_k{k}_distribuicao.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # ======================================
    # PERFIL PADRONIZADO DOS CLUSTERS
    # ======================================

    padronizados = X.copy()
    padronizados["Cluster"] = rotulos

    perfil_z = padronizados.groupby(
        "Cluster"
    )[variaveis].mean()

    perfil_z.to_csv(
        METRICAS / f"kmeans_k{k}_perfil_zscore.csv"
    )

    plt.figure(figsize=(11, 6))

    sns.heatmap(
        perfil_z,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0
    )

    plt.title(f"Perfil padronizado - K = {k}")

    plt.tight_layout()

    plt.savefig(
        GRAFICOS / f"kmeans_k{k}_perfil.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

# ==========================================
# COMPARACAO FINAL
# ==========================================

comparacao = pd.DataFrame(resultados)

comparacao.to_csv(
    METRICAS / "kmeans_comparacao.csv",
    index=False
)

print("\n=== COMPARACAO FINAL DO K-MEANS ===")
print(comparacao.round(4).to_string(index=False))

melhor = comparacao.loc[
    comparacao["silhouette"].idxmax()
]

print("\nMelhor K pelo Silhouette:",
      int(melhor["k"]))

print("Silhouette:", melhor["silhouette"])

print("\nA escolha definitiva deve considerar")
print("as metricas e a interpretacao dos grupos.")

plt.figure(figsize=(8, 5))

barras = plt.bar(
    comparacao["k"].astype(str),
    comparacao["silhouette"]
)

plt.bar_label(
    barras,
    fmt="%.4f",
    padding=4
)

plt.ylim(-1, 1)
plt.axhline(0, color="gray", linewidth=1)

plt.title("Comparacao do Silhouette Score")
plt.xlabel("Quantidade de clusters (K)")
plt.ylabel("Silhouette Score")

plt.tight_layout()

plt.savefig(
    GRAFICOS / "kmeans_comparacao.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nClusterizacao concluida com sucesso.")
print("Metricas:", METRICAS)
print("Graficos:", GRAFICOS)
