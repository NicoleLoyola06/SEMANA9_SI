# ============================================================
# PROYECTO AUTÓNOMO: SISTEMA INTELIGENTE DE PRIORIZACIÓN MÉDICA
# Curso: Sistemas Inteligentes
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import deque

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans

# ============================================================
# CREAR CARPETA RESULTADOS
# ============================================================

os.makedirs("resultados", exist_ok=True)

# ============================================================
# SISTEMA INTELIGENTE
# ============================================================

print("\n=== SISTEMA INTELIGENTE ===")

descripcion_sistema = {
    "percepcion": "Recibe datos clínicos del paciente",
    "razonamiento": "Aplica reglas médicas",
    "aprendizaje": "Entrena modelos de Machine Learning",
    "accion": "Recomienda prioridad de atención"
}

for clave, valor in descripcion_sistema.items():
    print(f"{clave.upper()}: {valor}")

# ============================================================
# CREACIÓN DEL DATASET
# ============================================================

print("\n=== GENERANDO DATASET ===")

np.random.seed(42)

n = 400

datos = pd.DataFrame({
    "edad": np.random.randint(5, 90, n),
    "temperatura": np.random.normal(37.2, 1.3, n),
    "oxigenacion": np.random.randint(82, 100, n),
    "dolor": np.random.randint(1, 10, n),
    "tos": np.random.randint(0, 2, n),
    "dificultad_respiratoria": np.random.randint(0, 2, n),
    "presion_alta": np.random.randint(0, 2, n),
    "diabetes": np.random.randint(0, 2, n)
})

# ============================================================
# VARIABLE OBJETIVO
# ============================================================

datos["riesgo_alto"] = (
    (datos["oxigenacion"] < 90) |
    (datos["temperatura"] > 38.5) |
    ((datos["dolor"] >= 8) & (datos["dificultad_respiratoria"] == 1)) |
    ((datos["edad"] > 65) & (datos["presion_alta"] == 1)) |
    ((datos["diabetes"] == 1) & (datos["temperatura"] > 38))
).astype(int)

print(datos.head())

print("\nDistribución de riesgo:")
print(datos["riesgo_alto"].value_counts())

# ============================================================
# SISTEMA EXPERTO
# ============================================================

print("\n=== SISTEMA EXPERTO ===")

def sistema_experto(paciente):

    if paciente["oxigenacion"] < 90:
        return "PRIORIDAD ALTA: baja oxigenación"

    elif paciente["temperatura"] > 38.5 and paciente["tos"] == 1:
        return "PRIORIDAD MEDIA-ALTA: posible infección respiratoria"

    elif paciente["dolor"] >= 8 and paciente["dificultad_respiratoria"] == 1:
        return "PRIORIDAD ALTA: dolor severo con dificultad respiratoria"

    elif paciente["edad"] > 65 and paciente["presion_alta"] == 1:
        return "PRIORIDAD MEDIA-ALTA: adulto mayor con presión alta"

    elif paciente["diabetes"] == 1 and paciente["temperatura"] > 38:
        return "PRIORIDAD MEDIA-ALTA: diabetes con fiebre"

    else:
        return "PRIORIDAD BAJA: monitoreo general"

paciente_prueba = datos.iloc[0]

print("\nPaciente de prueba:")
print(paciente_prueba)

print("\nRecomendación:")
print(sistema_experto(paciente_prueba))

# ============================================================
# BÚSQUEDA BFS
# ============================================================

print("\n=== ALGORITMO BFS ===")

grafo_posta = {
    "Recepcion": ["Triaje"],
    "Triaje": ["Medicina General", "Emergencia"],
    "Medicina General": ["Farmacia", "Laboratorio"],
    "Emergencia": ["Observacion"],
    "Laboratorio": ["Medicina General"],
    "Farmacia": [],
    "Observacion": []
}

def bfs(grafo, inicio, objetivo):

    cola = deque([[inicio]])
    visitados = set()

    while cola:

        camino = cola.popleft()
        nodo = camino[-1]

        if nodo == objetivo:
            return camino

        if nodo not in visitados:

            visitados.add(nodo)

            for vecino in grafo.get(nodo, []):

                nuevo_camino = list(camino)
                nuevo_camino.append(vecino)

                cola.append(nuevo_camino)

    return None

ruta = bfs(grafo_posta, "Recepcion", "Emergencia")

print("Ruta recomendada:")
print(ruta)

# ============================================================
# GRAFICO BFS
# ============================================================

plt.figure(figsize=(10, 2))

x = list(range(len(ruta)))
y = [1] * len(ruta)

plt.plot(x, y, marker='o')

for i, nodo in enumerate(ruta):
    plt.text(i, 1.02, nodo, ha='center')

plt.yticks([])
plt.title("Ruta BFS en la posta médica")

plt.savefig("resultados/ruta_bfs.png")

plt.close()

# ============================================================
# REGLA DE BAYES
# ============================================================

print("\n=== REGLA DE BAYES ===")

def bayes(p_enfermedad, p_sintoma_dado_enfermedad, p_sintoma):

    return (
        p_sintoma_dado_enfermedad * p_enfermedad
    ) / p_sintoma

probabilidad = bayes(
    p_enfermedad=0.10,
    p_sintoma_dado_enfermedad=0.85,
    p_sintoma=0.30
)

print("Probabilidad estimada:")
print(round(probabilidad, 3))

# ============================================================
# PREPROCESAMIENTO
# ============================================================

print("\n=== PREPROCESAMIENTO ===")

X = datos.drop("riesgo_alto", axis=1)
y = datos["riesgo_alto"]

scaler = StandardScaler()

X_escalado = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_escalado,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("Tamaño entrenamiento:", X_train.shape)
print("Tamaño prueba:", X_test.shape)

# ============================================================
# MODELOS DE MACHINE LEARNING
# ============================================================

print("\n=== ENTRENAMIENTO DE MODELOS ===")

modelos = {

    "Regresión Logística": LogisticRegression(max_iter=1000),

    "Árbol de Decisión": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "SVM": SVC(
        kernel="rbf",
        probability=True,
        random_state=42
    ),

    "Red Neuronal ANN": MLPClassifier(
        hidden_layer_sizes=(12, 8),
        max_iter=1000,
        random_state=42
    )
}

resultados = []

mejor_modelo_obj = None
mejor_f1 = 0
mejor_pred = None
mejor_nombre = ""

for nombre, modelo in modelos.items():

    modelo.fit(X_train, y_train)

    pred = modelo.predict(X_test)

    acc = accuracy_score(y_test, pred)
    pre = precision_score(y_test, pred)
    rec = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)

    resultados.append({
        "Modelo": nombre,
        "Accuracy": acc,
        "Precision": pre,
        "Recall": rec,
        "F1": f1
    })

    if f1 > mejor_f1:
        mejor_f1 = f1
        mejor_modelo_obj = modelo
        mejor_pred = pred
        mejor_nombre = nombre

    print(f"\nModelo: {nombre}")

    print("Accuracy:", round(acc, 3))
    print("Precision:", round(pre, 3))
    print("Recall:", round(rec, 3))
    print("F1-score:", round(f1, 3))

    print("Matriz de confusión:")
    print(confusion_matrix(y_test, pred))

resultados_df = pd.DataFrame(resultados)

print("\n=== COMPARACIÓN FINAL ===")
print(resultados_df)

# ============================================================
# MATRIZ DE CONFUSIÓN EN IMAGEN
# ============================================================

matriz = confusion_matrix(y_test, mejor_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=matriz
)

disp.plot()

plt.title(f"Matriz de Confusión - {mejor_nombre}")

plt.savefig("resultados/matriz_confusion.png")

plt.close()

# ============================================================
# CLUSTERING
# ============================================================

print("\n=== CLUSTERING K-MEANS ===")

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

datos["cluster"] = kmeans.fit_predict(X_escalado)

print(
    datos[
        ["edad", "temperatura", "oxigenacion", "dolor", "cluster"]
    ].head()
)

# ============================================================
# GRAFICO DE CLUSTERS
# ============================================================

plt.figure(figsize=(8, 6))

scatter = plt.scatter(
    datos["edad"],
    datos["oxigenacion"],
    c=datos["cluster"]
)

plt.xlabel("Edad")
plt.ylabel("Oxigenación")

plt.title("Clusters de pacientes (Edad vs Oxigenación)")

plt.savefig("resultados/clusters_edad_oxigenacion.png")

plt.close()

# ============================================================
# VISUALIZACIÓN DE MODELOS
# ============================================================

print("\n=== GENERANDO RESULTADOS ===")

plt.figure(figsize=(8, 5))

plt.bar(resultados_df["Modelo"], resultados_df["F1"])

plt.xticks(rotation=45)

plt.title("Comparación de modelos por F1-score")

plt.ylabel("F1-score")

plt.tight_layout()

plt.savefig("resultados/comparacion_modelos.png")

plt.close()

# ============================================================
# EXPORTAR ARCHIVOS
# ============================================================

resultados_df.to_csv(
    "resultados/metricas_modelos.csv",
    index=False
)

datos.to_csv(
    "resultados/dataset_con_clusters.csv",
    index=False
)

print("Archivos generados correctamente")

# ============================================================
# PREDICCIÓN FINAL
# ============================================================

print("\n=== PREDICCIÓN NUEVO PACIENTE ===")

nuevo_paciente = pd.DataFrame([{
    "edad": 70,
    "temperatura": 39.1,
    "oxigenacion": 88,
    "dolor": 8,
    "tos": 1,
    "dificultad_respiratoria": 1,
    "presion_alta": 1,
    "diabetes": 1
}])

print("\nNuevo paciente:")
print(nuevo_paciente)

print("\nSistema experto:")
print(
    sistema_experto(nuevo_paciente.iloc[0])
)

nuevo_paciente_escalado = scaler.transform(nuevo_paciente)

prediccion = mejor_modelo_obj.predict(
    nuevo_paciente_escalado
)[0]

if prediccion == 1:
    print("\nPredicción ML: RIESGO ALTO")
else:
    print("\nPredicción ML: RIESGO BAJO")

# ============================================================
# CONCLUSIONES
# ============================================================

print("\n=== CONCLUSIÓN DEL MODELO ===")

print(f"""
El modelo seleccionado fue: {mejor_nombre}

Este modelo presentó el mejor F1-score,
por lo que sería recomendable para
una posta médica debido a su capacidad
de detectar pacientes de alto riesgo.
""")

print("\n=== REFLEXIÓN ÉTICA ===")

print("""
Este sistema no reemplaza al médico.

Solo sirve como apoyo para priorizar pacientes.

Debe utilizarse respetando:
- privacidad de datos
- supervisión profesional
- transparencia
- prevención de sesgos
""")

print("\n=== FIN DEL PROYECTO ===")