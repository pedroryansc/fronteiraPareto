# 0. Importação das bibliotecas
import time
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier

# 1. Criação do dataset sintético
x,y = make_classification(n_samples=100000, n_features=20, n_informative=15, n_redundant=5, n_classes=2, random_state=42)

# 2. Separação dos dados nos conjunto de treinamento e de teste
x_treino, x_teste, y_treino, y_teste = train_test_split(x, y, test_size=0.2, random_state=42)

# 3. Definindo os modelos
modelos = {
    "DecisionTree" : DecisionTreeClassifier(),
    "Bagging (100 árvores)" : BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=100, random_state=42),
    "Random Forest (10 árvores)" : RandomForestClassifier(n_estimators=10, random_state=42),
    "Random Forest (50 árvores)" : RandomForestClassifier(n_estimators=50, random_state=42),
    "Random Forest (100 árvores)" : RandomForestClassifier(n_estimators=100, random_state=42)
}

# 4. Treinamento, Inferência (Tempo que leva para realizar uma previsão) e Coleta de Métricas
resultados = []

for nome, modelo in modelos.items():
    # Medindo o tempo de treinamento
    inicio_treino = time.time()
    modelo.fit(x_treino, y_treino)
    fim_treino = time.time()
    tempo_treino = fim_treino - inicio_treino

    # Medindo o tempo de inferência
    inicio_inferencia = time.time()
    y_pred = modelo.predict(x_teste)
    fim_inferencia = time.time()
    tempo_inferencia = fim_inferencia - inicio_inferencia

    acc = accuracy_score(y_teste, y_pred)

    resultados.append({"nome" : nome, "acuracia" : acc, "tempo_treino" : tempo_treino, "tempo_inferencia" : tempo_inferencia})

    print(f"{nome} | Acurácia: {acc:.4f} | Treino: {tempo_treino:.4f}s | Inferência: {tempo_inferencia:.4f}s")

# 5. Calculando a Fronteira de Pareto
def extrair_pareto(resultados_lista, chave_tempo):
    # Ordena do mais rápido para o mais lento
    ordenados = sorted(resultados_lista, key=lambda x: x[chave_tempo])
    fronteira = []
    max_acc_atual = 0.0

    for res in ordenados:
        if res["acuracia"] > max_acc_atual:
            max_acc_atual = res["acuracia"]
            fronteira.append(res)
    
    return fronteira

pareto_treino = extrair_pareto(resultados, "tempo_treino")
pareto_inferencia = extrair_pareto(resultados, "tempo_inferencia")

# 6. Visualização da fronteira de pareto
fig,(ax1, ax2) = plt.subplots(1, 2, figsize=(16,7))
fig.suptitle("Fronteira de Pareto")

# Gráfico 1: Treinamento
ax1.scatter([r["tempo_treino"] for r in resultados], [r["acuracia"] for r in resultados])
ax1.plot([r["tempo_treino"]])