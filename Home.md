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

<img width="913" height="801" alt="2025-10-07_10-08-57" src="https://github.com/user-attachments/assets/04964b4a-d537-4fac-a89c-6abf39b296bf" />
![Image1](https://github.com/user-attachments/assets/1a886791-5eef-48cc-a98e-9f549ec0abd1)


![Image1](https://github.com/user-attachments/assets/bcb9edef-68d7-4ccb-908c-6ccbf1e09ce5)
![Image](https://github.com/user-attachments/assets/29f64ee0-9652-4d1b-93ac-de91df5284ba)
