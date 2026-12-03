# Moderna mRNA Vaccine Clinical Safety & Dosage Intelligence Platform (mRNA-VIP)

An AI-powered educational prototype that combines Machine Learning, Self-Attention, Retrieval-Augmented Generation (RAG), and Large Language Models (LLMs) to demonstrate patient reaction risk prediction and structured safety report generation.

> **Disclaimer:** This project is an educational AI prototype. It is not a medical device and must not be used for real-world diagnosis, treatment, vaccine dosage decisions, or clinical decision-making.

---

## 1. Project Overview

The Moderna mRNA Vaccine Clinical Safety & Dosage Intelligence Platform (mRNA-VIP) demonstrates how AI techniques can be integrated into a prototype for patient safety analysis.

The system uses patient data to predict reaction risk, applies a simplified self-attention mechanism, retrieves relevant information from a safety guideline document, and generates structured patient safety reports using an LLM.

## 2. Key Features

- Patient data cleaning and exploratory data analysis
- Machine Learning-based reaction risk prediction
- Logistic Regression and Random Forest model comparison
- Self-Attention mechanism using NumPy
- Retrieval-Augmented Generation (RAG) using ChromaDB
- Guideline retrieval using sentence-transformer embeddings
- LLM-powered structured report generation using Gemini
- Pydantic-based report validation
- Dashboard visualization of model performance, attention weights, and latency

## 3. Project Visualizations

### 3.1 Project Dashboard

![mRNA-VIP Dashboard](outputs/figures/dashboard.png)

### 3.2 Self-Attention Heatmap

![Self-Attention Heatmap](outputs/figures/attention_heatmap.png)

### 3.3 Logistic Regression – Classification Report

[View Logistic Regression Classification Report](outputs/figures/logistic_regression_classification_report.txt)

### 3.4 Logistic Regression – Confusion Matrix

![Logistic Regression Confusion Matrix](outputs/figures/logistic_regression_confusion_matrix.png)

### 3.5 Random Forest – Classification Report

[View Random Forest Classification Report](outputs/figures/random_forest_classification_report.txt)

### 3.6 Random Forest – Confusion Matrix

![Random Forest Confusion Matrix](outputs/figures/random_forest_confusion_matrix.png)

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Deep Learning Concepts | Self-Attention, NumPy |
| Embeddings | Sentence Transformers |
| RAG | LangChain, ChromaDB |
| LLM | Google Gemini |
| Validation | Pydantic |
| Visualization | Matplotlib, Seaborn |
| Model Persistence | Joblib |
| Development Environment | VS Code, Jupyter Notebook |

## 5. Machine Learning Results

Two classification models were trained and evaluated.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 71% | 64% |
| F1-Score | 0.7010 | 0.6250 |

Logistic Regression achieved a higher F1-score and was selected as the final risk prediction model.

## 6. Dashboard Insights

The dashboard presents three main visualizations:

- **ROC Curve:** Displays model discrimination performance. The observed AUC is approximately 0.791.
- **Self-Attention Heatmap:** Visualizes attention weights across the input nucleotide sequence.
- **Latency Analysis:** Displays RAG retrieval and LLM report generation time.

| Operation | Recorded Latency |
|---|---:|
| RAG Retrieval | 0.089 seconds |
| LLM Report Generation | 2.259 seconds |
| Combined | 2.348 seconds |

*These are recorded execution measurements and may vary between runs.*

## 7. Project Structure

```text
MRNA-VIP/
│
├── data/
│   ├── patient_records.csv
│   ├── patient_records_clean.csv
│   ├── mrna_safety_guidelines.txt
│   └── Moderna_mRNA_Safety_Guidelines.docx
│
├── notebooks/
│   ├── 01_data_eda.ipynb
│   └── 02_attention_math.ipynb
│
├── outputs/
│   ├── chroma_store/
│   ├── figures/
│   │   ├── attention_heatmap.png
│   │   ├── dashboard.png
│   │   ├── logistic_regression_classification_report.txt
│   │   ├── logistic_regression_confusion_matrix.png
│   │   ├── random_forest_classification_report.txt
│   │   └── random_forest_confusion_matrix.png
│   │
│   ├── reports/
│   │   ├── patient_safety_report.json
│   │   ├── patient_safety_report.md
│   │   ├── rag_retrieval_log.txt
│   │   └── report_generation_metrics.json
│   │
│   ├── risk_model.joblib
│   ├── standard_scaler.joblib
│   ├── label_encoder.joblib
│   └── model_comparison.txt
│
├── src/
│   ├── attention.py
│   ├── dashboard.py
│   ├── rag_index.py
│   ├── report_generator.py
│   ├── risk_model.py
│   └── schemas.py
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 8. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/shazia-anwar/MRNA-VIP.git
cd MRNA-VIP
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Gemini API Key

Create a `.env` file in the project root directory.

Add your API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

Do not upload your actual `.env` file or API key to GitHub.

## 9. Running the Project

Run the Python modules from the project root directory.

**1. Train the Machine Learning model**

```bash
python src/risk_model.py
```

**2. Run the Self-Attention module**

```bash
python src/attention.py
```

**3. Build the RAG index**

```bash
python src/rag_index.py
```

**4. Generate the Patient Safety Report**

```bash
python src/report_generator.py
```

**5. Generate the Dashboard**

```bash
python src/dashboard.py
```

Generated figures and reports are saved in the `outputs/` directory.

## 10. Generated Reports

The project generates structured patient safety reports in two formats:

- `outputs/reports/patient_safety_report.json`
- `outputs/reports/patient_safety_report.md`

It also stores RAG retrieval logs and report generation latency metrics.

## 11. Limitations

- The dataset is used for educational and prototype purposes.
- Model predictions are not clinically validated.
- The self-attention implementation is a simplified mathematical demonstration.
- RAG responses depend on the quality and relevance of the source guideline document.
- LLM-generated reports may contain errors and require human review.
- The system must not be used for actual patient care or vaccine dosage decisions.

## 12. Future Improvements

- Improve model performance through additional data and validation.
- Implement more robust retrieval evaluation.
- Add a user-friendly interactive interface.
- Improve report evaluation and factual consistency.
- Explore deployment in a controlled demonstration environment.

## 13. Author

**Shazia Anwar**

GitHub: [shazia-anwar](https://github.com/shazia-anwar)

---

*Developed as an AI/ML educational project demonstrating Machine Learning, Self-Attention, Retrieval-Augmented Generation, and LLM-based report generation.*