# 🌾 LLM-Powered Telemetry Insights for Growers

An end-to-end AI system that helps growers understand **equipment telemetry anomalies** in plain English.  
It uses **LSTM-based anomaly detection**, **FAISS + RAG retrieval**, and the **Groq LLM API** to generate actionable insights and recommendations — all accessible via an intuitive **Streamlit dashboard**.

---

## 🚜 Overview

| Component | Description |
|------------|--------------|
| **Data Source** | [AI4I 2020 Predictive Maintenance Dataset (UCI / Kaggle)](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification) |
| **Goal** | Detect and explain machine anomalies for non-technical users |
| **Tech Stack** | Python, TensorFlow (LSTM), FAISS, Sentence Transformers, Groq API, Streamlit |
| **Embedding Model** | `BAAI/bge-small-en-v1.5` |
| **LLM Backend** | Groq model (e.g. `llama-3.1-70b-versatile`) |
| **Frontend** | Streamlit dashboard |
| **Storage** | Artifacts saved locally (`./artifacts/`) for reproducibility |

---

## 🧩 Features

✅ **LSTM-based anomaly detection** using sliding windows (temporal simulation)  
✅ **RAG (Retrieval-Augmented Generation)** with FAISS + BGE embeddings  
✅ **Groq LLM** to produce actionable, plain-English diagnostics  
✅ **Streamlit dashboard** for natural-language queries  
✅ **Evaluation pipeline** measuring retrieval recall, speed, and TTR reduction  
✅ **40% reduction in simulated time-to-resolution** vs manual lookup  

---

## 📊 Dataset Description

- 10,000 rows of simulated industrial equipment telemetry:
  - **Type, Air Temperature, Process Temperature, Rotational Speed, Torque, Tool Wear, Target, Failure Type**
- `Target` = binary failure indicator (1 = failure)
- `Failure Type` (categorical, not used as feature to avoid leakage)
- Positive class ≈ **3.39%** (highly imbalanced)

---

## Tech Stack

- LLM Backend: Groq API (llama-3.1-70b-versatile)
- Vector DB: FAISS (cosine similarity)
- Embeddings: BAAI/bge-small-en-v1.5
- ML: TensorFlow, scikit-learn
- Frontend: Streamlit
- Evaluation: Self-Recall@K, Time-to-Resolution



