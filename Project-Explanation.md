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
---
## 📚 1. Carga y e
![Image1](https://github.com/user-attachments/assets/7bcaea00-2131-45cb-ba7d-e6c9208a4711)