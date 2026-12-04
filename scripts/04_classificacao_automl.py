from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from pycaret.classification import ClassificationExperiment

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from sklearn.tree import plot_tree, export_text

# ==========================================
# CONFIGURACAO
# ==========================================

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "data" / "processed"
METRICAS = RAIZ / "resultados" / "metricas"
GRAFICOS = RAIZ / "resultados" / "graficos"

METRICAS.mkdir(parents=True, exist_ok=True)
GRAFICOS.mkdir(parents=True, exist_ok=True)

# Carregar base preparada
df = pd.read_csv(DADOS / "churn_preparado.csv")

assert df.shape == (7043, 20)
assert df.isna().sum().sum() == 0
assert set(df["Churn"].unique()) == {0, 1}

print("\n=== CLASSIFICACAO COM AUTOML ===")
print("Dimensoes da base:", df.shape)

# ==========================================
# CONFIGURACAO DO PYCARET
# ==========================================

exp = ClassificationExperiment()

exp.setup(
    data=df,
    target="Churn",
    train_size=0.8,
    session_id=42,
    data_split_shuffle=True,
    data_split_stratify=True,
    fold_strategy="stratifiedkfold",
    fold=5,
    fold_shuffle=True,
    fix_imbalance=False,
    normalize=False,
    feature_selection=False,
    remove_outliers=False,
    n_jobs=2,
    html=False,
    verbose=False
)

print("\nConfiguracao do PyCaret concluida.")

# ==========================================
# DIVISAO TREINO E TESTE
# ==========================================

X_train = exp.get_config("X_train")
X_test = exp.get_config("X_test")

y_train = exp.get_config("y_train")
y_test = exp.get_config("y_test")

assert len(X_train) + len(X_test) == len(df)

assert set(X_train.index).isdisjoint(
    X_test.index
)

print("\n=== DIVISAO DOS DADOS ===")
print("Treinamento:", len(X_train))
print("Teste:", len(X_test))

distribuicao = pd.DataFrame({
    "base_completa": df["Churn"].value_counts(),
    "treinamento": y_train.value_counts(),
    "teste": y_test.value_counts()
}).sort_index()

distribuicao.index.name = "Churn"

print("\nDistribuicao das classes:")
print(distribuicao)

distribuicao.to_csv(
    METRICAS / "classificacao_divisao_dados.csv"
)

# ==========================================
# TREINAMENTO DA ARVORE DE DECISAO
# ==========================================

print("\n=== TREINANDO DECISION TREE ===")

dt = exp.create_model(
    "dt",
    max_depth=5,
    fold=5,
    verbose=False
)

cv_dt = exp.pull().copy()

cv_dt.to_csv(
    METRICAS / "decision_tree_validacao_cruzada.csv"
)

print(cv_dt.to_string())
print("\nProfundidade real:", dt.get_depth())

# ==========================================
# TREINAMENTO DO RANDOM FOREST
# ==========================================

print("\n=== TREINANDO RANDOM FOREST ===")

rf = exp.create_model(
    "rf",
    n_estimators=100,
    fold=5,
    verbose=False
)

cv_rf = exp.pull().copy()

cv_rf.to_csv(
    METRICAS / "random_forest_validacao_cruzada.csv"
)

print(cv_rf.to_string())

# ==========================================
# AVALIACAO DOS MODELOS NO TESTE
# ==========================================

resultados = []

def avaliar_modelo(modelo, nome, arquivo):

    print("\n" + "=" * 60)
    print("AVALIACAO:", nome.upper())
    print("=" * 60)

    previsoes = exp.predict_model(
        modelo,
        verbose=False
    )

    real = previsoes["Churn"].astype(int)
    previsto = previsoes["prediction_label"].astype(int)

    assert len(real) == len(X_test)

    matriz = confusion_matrix(
        real,
        previsto,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matriz.ravel()

    metricas = {
        "modelo": nome,
        "acuracia": accuracy_score(real, previsto),
        "precisao": precision_score(
            real, previsto, zero_division=0
        ),
        "recall": recall_score(
            real, previsto, zero_division=0
        ),
        "f1_score": f1_score(
            real, previsto, zero_division=0
        ),
        "verdadeiros_negativos": tn,
        "falsos_positivos": fp,
        "falsos_negativos": fn,
        "verdadeiros_positivos": tp
    }

    resultados.append(metricas)

    print("\nMetricas:")
    for chave, valor in metricas.items():
        print(f"{chave}: {valor}")

    print("\nMatriz de confusao:")
    print(matriz)

    relatorio = classification_report(
        real,
        previsto,
        labels=[0, 1],
        target_names=["Nao cancelou", "Cancelou"],
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(relatorio).T.to_csv(
        METRICAS / f"{arquivo}_relatorio.csv"
    )

    pd.DataFrame(
        matriz,
        index=["Real 0", "Real 1"],
        columns=["Previsto 0", "Previsto 1"]
    ).to_csv(
        METRICAS / f"{arquivo}_matriz_confusao.csv"
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=["Nao cancelou", "Cancelou"]
    ).plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(f"Matriz de confusao - {nome}")
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")

    fig.tight_layout()

    fig.savefig(
        GRAFICOS / f"{arquivo}_matriz_confusao.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


avaliar_modelo(dt, "Decision Tree", "07_decision_tree")
avaliar_modelo(rf, "Random Forest", "08_random_forest")

# ==========================================
# IMPORTANCIA DAS VARIAVEIS
# ==========================================

features = exp.get_config(
    "X_train_transformed"
).columns.tolist()

def importancia_variaveis(modelo, nome, arquivo):

    assert len(features) == len(
        modelo.feature_importances_
    )

    importancia = pd.DataFrame({
        "variavel": features,
        "importancia": modelo.feature_importances_
    }).sort_values(
        "importancia",
        ascending=False
    )

    importancia.to_csv(
        METRICAS / f"{arquivo}_importancia.csv",
        index=False
    )

    print(f"\n=== TOP 3 - {nome.upper()} ===")
    print(importancia.head(3).to_string(index=False))

    top = importancia.head(10).sort_values(
        "importancia"
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        top["variavel"],
        top["importancia"]
    )

    plt.title(f"Importancia das variaveis - {nome}")
    plt.xlabel("Importancia por reducao de impureza")

    plt.tight_layout()

    plt.savefig(
        GRAFICOS / f"{arquivo}_importancia.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


importancia_variaveis(
    dt, "Decision Tree", "09_decision_tree"
)

importancia_variaveis(
    rf, "Random Forest", "10_random_forest"
)

# ==========================================
# VISUALIZACAO DA ARVORE DE DECISAO
# ==========================================

indice_raiz = dt.tree_.feature[0]

variavel_raiz = (
    features[indice_raiz]
    if indice_raiz >= 0
    else "Sem divisao"
)

print("\n=== VARIAVEL RAIZ DA ARVORE ===")
print("Variavel:", variavel_raiz)
print("Profundidade:", dt.get_depth())

regras = export_text(
    dt,
    feature_names=features,
    max_depth=5
)

with open(
    METRICAS / "decision_tree_regras.txt",
    "w",
    encoding="utf-8"
) as arquivo:

    arquivo.write(f"Variavel raiz: {variavel_raiz}\n")
    arquivo.write(f"Profundidade: {dt.get_depth()}\n\n")
    arquivo.write(regras)

# Visualizacao completa
plt.figure(figsize=(32, 16))

plot_tree(
    dt,
    feature_names=features,
    class_names=["Nao cancelou", "Cancelou"],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Arvore de decisao - Profundidade 5")

plt.savefig(
    GRAFICOS / "11_arvore_decisao_completa.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close()

# Visualizacao simplificada
plt.figure(figsize=(16, 9))

plot_tree(
    dt,
    feature_names=features,
    class_names=["Nao cancelou", "Cancelou"],
    filled=True,
    rounded=True,
    max_depth=2,
    fontsize=10
)

plt.title("Arvore de decisao - Primeiros niveis")

plt.savefig(
    GRAFICOS / "12_arvore_decisao_resumida.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# COMPARACAO FINAL
# ==========================================

comparacao = pd.DataFrame(resultados)

comparacao.to_csv(
    METRICAS / "classificacao_comparacao.csv",
    index=False
)

print("\n=== COMPARACAO FINAL DOS MODELOS ===")

colunas_metricas = [
    "acuracia",
    "precisao",
    "recall",
    "f1_score"
]

print(
    comparacao[
        ["modelo"] + colunas_metricas
    ].round(4).to_string(index=False)
)

ax = comparacao.set_index(
    "modelo"
)[colunas_metricas].T.plot(
    kind="bar",
    figsize=(10, 6),
    rot=0
)

ax.set_ylim(0, 1.12)
ax.set_ylabel("Valor da metrica")
ax.set_title("Comparacao dos modelos de classificacao")

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    GRAFICOS / "13_comparacao_classificacao.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nClassificacao concluida com sucesso.")
print("Metricas:", METRICAS)
print("Graficos:", GRAFICOS)
