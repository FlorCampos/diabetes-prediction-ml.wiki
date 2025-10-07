# 🩺 Predicción de Diabetes con Machine Learning

## 🎯 Objetivo
Predecir si una persona **tiene o no diabetes** usando información médica (edad, nivel de glucosa, presión arterial, IMC, etc.).

Este es un problema de **clasificación binaria**:
- `0` → No tiene diabetes  
- `1` → Tiene diabetes  

---

## 🧩 Paso 1 — Importar librerías

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

Qué hace cada una:

Pandas / Numpy: manejo de datos y cálculos numéricos.

train_test_split: divide el dataset en entrenamiento y prueba.

StandardScaler: normaliza los valores de entrada.

Modelos: Logistic Regression, Random Forest, XGBoost → algoritmos que aprenden a clasificar.

Metrics: permiten medir la calidad de las predicciones.
