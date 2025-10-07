# 🩺 Diabetes Prediction with Machine Learning | Predicción de Diabetes con Machine Learning

## 🎯 Objetive | Objectivo
Predecir si una persona **tiene o no diabetes** usando información médica (edad, nivel de glucosa, presión arterial, IMC, etc.).

To predict whether a person has diabetes or not using medical indicators such as age, glucose level, blood pressure, BMI, etc.  

Este es un problema de **clasificación binaria**:
- `0` → No tiene diabetes  
- `1` → Tiene diabetes  

---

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
texto prueba


![Image1](https://florcampos.github.io/Image1.jpg)
![Image1](https://github.com/user-attachments/assets/e74224d2-b9a5-4e9e-b1e5-d2c510940d8d)
![alt](https://florcampos.github.io/diabetes-prediction-ml/Image1.jpg)

![alt](https://florcampos.github.io/diabetes-prediction-ml/Image1.jpg)
![Image1](https://github.com/user-attachments/assets/7bcaea00-2131-45cb-ba7d-e6c9208a4711)
![Image1](Images/Image1.jpg)
![Image1](https://florcampos.github.io/diabetes-prediction-ml/Image1.jpg)
![Image1](https://github.com/florcampos/diabetes-prediction-ml.wiki/raw/main/images/Image1.jpg)

![Image1](https://github.com/user-attachments/assets/f26cee05-1070-42ba-939e-3034c21795b4)




