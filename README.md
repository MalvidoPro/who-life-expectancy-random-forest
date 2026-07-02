# Análisis Predictivo de Datos de Salud Global (Dataset OMS)

Este repositorio contiene una implementación del algoritmo **Random Forest** para predecir la esperanza de vida (`Life_expectancy`) utilizando datos proporcionados por la Organización Mundial de la Salud (OMS)[cite: 6]. 

El proyecto incluye dos enfoques: una construcción algorítmica nativa (*from scratch*)[cite: 7] y una implementación mediante la librería `scikit-learn`[cite: 4].

## ⚙️ Procesamiento de Datos

El módulo de preprocesamiento (`preprocessing.py`) prepara los datos para el modelado mediante los siguientes pasos:
* **Reducción de dimensionalidad:** Eliminación de características redundantes con correlación superior a 0.9 (`Under_five_deaths`, `Thinness_five_nine_years`, `Income_composition_of_resources`)[cite: 6].
* **Codificación:** Aplicación de *Label Encoding* para transformar las variables categóricas en valores numéricos procesables por el algoritmo[cite: 6].

## 🧠 Implementación "From Scratch"

Se ha programado el núcleo del algoritmo sin dependencias de librerías de Machine Learning para exponer el funcionamiento interno del modelo:
* **Árbol de Decisión (`DecisionTree`):** Implementación de la lógica de partición basada en la reducción de varianza para determinar el umbral óptimo de corte (*best split*)[cite: 7].
* **Random Forest (`RandomForestRegressor`):** Estructuración del ensamblado mediante *Bootstrap Aggregating* (Bagging) y selección de un subconjunto aleatorio de características por nodo[cite: 7].
* **Métricas:** Cálculo implementado mediante `NumPy` de las métricas MSE, RMSE, MAE, R-cuadrado y NRMSE[cite: 3].

## 🛡️ Validación y Explicabilidad

Para la evaluación del modelo se aplican las siguientes metodologías:
* **Validación Cruzada (`GroupKFold`):** Dado que el dataset tiene estructura de panel, las observaciones se agrupan por la variable `Country`[cite: 3, 4, 6]. Esto asegura que los registros de un mismo país no se dividan entre los conjuntos de entrenamiento y prueba, previniendo la fuga de datos (*data leakage*)[cite: 3].
* **Ajuste de Hiperparámetros:** Uso de `GridSearchCV` para evaluar combinaciones de estimadores y profundidad, minimizando el RMSE[cite: 4].
* **Análisis SHAP:** Integración de la librería `shap` para extraer la importancia relativa de cada característica en las predicciones finales del modelo[cite: 4].

## 🌐 Arquitectura de Código

El proyecto sigue una estructura modular. La separación lógica entre la carga/preprocesamiento de datos (`preprocessing.py`)[cite: 6] y el modelado predictivo facilita su posible evolución técnica. Esta separación permitiría empaquetar el modelo como un microservicio independiente y exponer sus funciones a través de una API REST (recibiendo y enviando datos en formato JSON) para su integración en sistemas *Front-End*.