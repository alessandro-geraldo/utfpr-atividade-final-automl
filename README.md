# Atividade Final - AutoML | UTFPR

## Previsao de cancelamento e segmentacao de clientes

Projeto academico desenvolvido para a pos-graduacao
da Universidade Tecnologica Federal do Parana (UTFPR).

## Objetivo

Aplicar tecnicas de aprendizado supervisionado e nao
supervisionado utilizando a ferramenta AutoML PyCaret.

## Bases de dados

### Parte A - Telco Customer Churn

- 7.043 registros
- 21 colunas originais
- Variavel-alvo: Churn
- Fonte: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### Parte B - Credit Card Dataset for Clustering

- 8.950 registros
- 18 colunas originais
- 5 variaveis selecionadas para clusterizacao
- Fonte: https://www.kaggle.com/datasets/arjunbhasin2013/ccdata

## Tecnologias

- Python 3.11
- PyCaret 3.3.2
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- GitHub Codespaces

## Metodologia

1. Analise exploratoria dos dados.
2. Investigacao de inconsistencias.
3. Preparacao e limpeza dos dados.
4. Classificacao com Decision Tree e Random Forest.
5. Validacao cruzada estratificada com 5 folds.
6. Avaliacao em conjunto de teste independente.
7. Clusterizacao com K-Means.
8. Interpretacao dos resultados.

## Resultados da classificacao

| Modelo | Acuracia | Precisao | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Decision Tree | 79,84% | 63,47% | 56,68% | 59,89% |
| Random Forest | 78,71% | 62,25% | 50,27% | 55,62% |

Modelo selecionado: Decision Tree com profundidade 5.

A variavel raiz foi Contract_Month-to-month.

## Resultados da clusterizacao

| K | Silhouette | Calinski-Harabasz | Davies-Bouldin |
|---|---:|---:|---:|
| 4 | 0,3833 | 3418,23 | 0,9745 |
| 6 | 0,3984 | 3520,13 | 0,9818 |

Modelo selecionado: K-Means com 6 clusters.

## Perfis identificados

- Cluster 0: consumidores frequentes.
- Cluster 1: baixa utilizacao em compras.
- Cluster 2: alto pagamento integral.
- Cluster 3: clientes com saldo elevado.
- Cluster 4: consumidores de alto volume.
- Cluster 5: usuarios intensivos de adiantamentos.

## Como executar

Utilize Python 3.11 e crie um ambiente virtual.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

Baixe as bases originais do Kaggle e coloque os
seguintes arquivos na pasta data/raw:

- WA_Fn-UseC_-Telco-Customer-Churn.csv
- CC GENERAL.csv

Execute os scripts na ordem:

    python scripts/01_analise_exploratoria.py
    python scripts/02_graficos_exploratorios.py
    python scripts/03_preparacao_dados.py
    python scripts/04_classificacao_automl.py
    python scripts/05_clusterizacao_automl.py

Os resultados serao armazenados nas pastas:

- resultados/metricas
- resultados/graficos

## Limitacoes e aspectos eticos

Os modelos possuem finalidade academica.

A classificacao apresenta falsos negativos relevantes,
e os clusters possuem sobreposicao entre os perfis.

Os resultados nao devem ser utilizados isoladamente
para decisoes automatizadas sobre concessao de credito,
inadimplencia ou tratamento discriminatorio de clientes.

## Instituicao

Universidade Tecnologica Federal do Parana - UTFPR.

Ano: 2026.
