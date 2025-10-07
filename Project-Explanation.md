## 🧠 Descripción general del proyecto | Project Overview

🇪🇸 Este proyecto aplica algoritmos de **Machine Learning supervisado** para analizar datos clínicos reales (Pima Indians Diabetes Dataset).  
🇬🇧 This project applies **supervised Machine Learning algorithms** to analyze real clinical data (Pima Indians Diabetes Dataset).  

📊 Se entrenaron tres modelos / Three models were trained:
- Logistic Regression 🧩  
- Random Forest 🌳  
- XGBoost ⚡  

El objetivo es comparar su desempeño y comprender qué variables médicas son más relevantes.  
The goal is to compare their performance and understand which medical features are most important.

---

## 📚 1. Carga y exploración de datos | Data Loading and Exploration

```python
import pandas as pd

df = pd.read_csv("diabetes.csv")
df.head() 
```
| Feature                  | Description                      |
| ------------------------ | -------------------------------- |
| Pregnancies              | Number of times pregnant         |
| Glucose                  | Plasma glucose concentration     |
| BloodPressure            | Diastolic blood pressure (mm Hg) |
| SkinThickness            | Triceps skin fold thickness (mm) |
| Insulin                  | 2-Hour serum insulin (mu U/ml)   |
| BMI                      | Body Mass Index                  |
| DiabetesPedigreeFunction | Family history of diabetes       |
| Age                      | Age (years)                      |
| Outcome                  | 1 = Diabetes, 0 = No Diabetes    |

🧩 En este dataset cada fila representa un paciente y cada columna una medición médica.
🧩 Each row represents a patient and each column a medical measurement.  

📸 Imagen de la tabla o gráfico con df.head()
![Image1](https://github.com/user-attachments/assets/f86d67d3-c8f9-49de-a7e0-48cc4c5b6654)

---
## ⚙️ 2. Preparación de datos | Data Preparation

🇪🇸 Separamos las variables de entrada (features) y la variable de salida (target).  
🇬🇧 We separate the input variables (features) from the output variable (target).
```python
X = df.drop("Outcome", axis=1)
y = df["Outcome"]
```
Luego dividimos los datos en entrenamiento y prueba.  
Then we split into training and testing sets:

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

💡 El parámetro stratify=y garantiza que haya la misma proporción de pacientes con y sin diabetes en ambos conjuntos.  
💡 The stratify=y parameter ensures the same proportion of diabetic and non-diabetic patients in both sets.

---

## ⚖️ 3. Escalado de variables | Feature Scaling

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

```
📏 Por qué escalar / Why scaling matters:

- 🇪🇸 Las variables médicas tienen diferentes unidades (por ejemplo, glucosa ~200, edad ~50).  
  🇬🇧 Medical variables have different units (e.g., glucose ~200, age ~50).  

- Escalarlas ayuda a los modelos a aprender de manera más equilibrada.  
  Scaling helps models learn more evenly.  

---


## 🤖 4. Entrenamiento de modelos | Model Training

```python
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
}

```
- 🇪🇸 Entrenamos cada modelo con los datos escalados.  
  🇬🇧 Each model is trained using the scaled data.  

```python
for name, model in models.items():
    model.fit(X_train_scaled, y_train)

```
- 📊 Estos algoritmos aprenden patrones que distinguen entre pacientes con y sin diabetes.  
      These algorithms learn patterns that differentiate diabetic from non-diabetic patients.
---

## 📈 5. Evaluación de desempeño | Model Evaluation. 

```python
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

```
| Métrica            | Descripción (ES)                                                      | Description (EN)                                       |
| ------------------- | --------------------------------------------------------------------- | ------------------------------------------------------ |
| Accuracy            | Porcentaje de predicciones correctas                                 | % of correct predictions                               |
| Precision           | De los diagnosticados como diabetes, cuántos realmente lo son         | Of those predicted diabetic, how many truly are        |
| Recall (Sensibilidad) | De todos los pacientes con diabetes, cuántos fueron detectados       | Of all diabetic patients, how many were detected       |
| F1-Score            | Balance entre Precision y Recall                                     | Balance between Precision and Recall                   |
| ROC-AUC             | Qué tan bien el modelo separa ambas clases                           | Model’s ability to separate both classes               |
