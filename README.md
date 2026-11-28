<div align="center">

# 🎫 SupportIQ

### Smart Support Ticket Classification & Routing System

*Turn raw customer messages into structured, prioritized and routed support tickets, using classical NLP only.*

<br>

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Analytics-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![No LLMs](https://img.shields.io/badge/No%20Transformers%20%7C%20No%20LLM%20APIs-2DD4BF?style=for-the-badge)

<br>

[Features](#-features) ·
[How it works](#-how-it-works) ·
[Quick start](#-quick-start) ·
[CSV format](#-csv-upload-format) ·
[Evaluation](#-model-evaluation) ·
[Roadmap](#-roadmap)

### 🚀 [Live Demo](https://smruthi-smart-support-ticket-system.streamlit.app/) &nbsp;|&nbsp; 📂 [Repository](https://github.com/smruthijha/Smart-support-ticket-system)
</div>

---

## 📖 Overview

**SupportIQ** is an end-to-end NLP and machine-learning application that **classifies** customer support tickets, **estimates priority**, **analyzes basic sentiment**, and **recommends the right support department**.

> [!NOTE]
> This project intentionally does **not** use Transformers, large language models, or generative AI APIs. Everything runs locally with a classical, explainable NLP pipeline.

<!--
📸 Add a screenshot of your app here:
<div align="center"><img src="docs/screenshot.png" width="900" alt="SupportIQ dashboard"></div>
-->

---

## ✨ Features

| | Feature | Description |
|---|---|---|
| 🎯 | **Ticket classification** | Predicts one of six categories using TF-IDF + Logistic Regression |
| 🚦 | **Priority estimation** | Transparent, keyword-based rules with a human-readable reason |
| 💬 | **Sentiment analysis** | Lightweight lexicon-based sentiment estimation |
| 🧭 | **Department routing** | Maps each predicted category to the responsible team |
| 📥 | **Single & bulk input** | Analyze one ticket or upload a whole CSV |
| 🗂️ | **Ticket management** | Filter by category, priority and sentiment, then export to CSV |
| 📊 | **Analytics dashboard** | Interactive Plotly charts for distribution, workload and confidence |
| 🧪 | **Model evaluation** | Holdout accuracy, precision, recall and F1-score |

---

## ⚙️ How it works

```mermaid
flowchart LR
    A[📨 Customer message] --> B[🧹 Text preprocessing]
    B --> C[🔢 TF-IDF<br/>unigrams + bigrams]
    C --> D[🎯 Logistic Regression<br/>category + confidence]
    A --> E[🚦 Priority rules]
    A --> F[💬 Sentiment lexicon]
    D --> G[🧭 Department routing]
    D --> H[(📋 Structured ticket)]
    E --> H
    F --> H
    G --> H
```

1. **Understand**: ticket text is normalized and converted into TF-IDF features (unigrams and bigrams).
2. **Classify**: a Logistic Regression model predicts the most likely category and its confidence.
3. **Prioritize**: transparent keyword rules estimate urgency and explain why.
4. **Route**: the predicted category is mapped to a responsible department.

> Priority and sentiment are deliberately implemented as **baseline rules**, not presented as trained ML models.

### 🏷️ Ticket categories

| # | Category | # | Category |
|---|----------|---|----------|
| 1 | 🔑 Account Access | 4 | 📦 Order and Delivery |
| 2 | 💳 Billing | 5 | ❓ General Enquiry |
| 3 | 🛠️ Technical Support | 6 | 🔒 Security |

---

## 🧰 Technology stack

| Layer | Tools |
|-------|-------|
| **Language & data** | Python, Pandas, NumPy |
| **Machine learning** | scikit-learn (`TfidfVectorizer`, `LogisticRegression`) |
| **Interface** | Streamlit |
| **Visualization** | Plotly |
| **Persistence** | Joblib |

---

## 📁 Project structure

```text
Smart-Support-Ticket-System/
├── app.py                      # Streamlit application
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml             # Dark theme settings
├── data/
│   └── support_tickets.csv     # Labelled sample dataset
├── models/                     # Trained model is created automatically
├── modules/
│   ├── preprocessing.py        # Text cleaning
│   ├── classification.py       # Training, prediction, evaluation
│   ├── priority_detection.py   # Keyword-based priority rules
│   ├── sentiment_analysis.py   # Lexicon-based sentiment
│   └── ticket_routing.py       # Category → department mapping
└── utils/
    └── visualizations.py       # Plotly chart helpers
```

---

## 🚀 Quick start

### 1️⃣ Create and activate a virtual environment

<details open>
<summary><b>🪟 Windows (PowerShell)</b></summary>

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```
</details>

<details open>
<summary><b>🍎 macOS / 🐧 Linux</b></summary>

```bash
python3 -m venv venv
source venv/bin/activate
```
</details>

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Launch the application

```bash
python -m streamlit run app.py
```

Then open the local URL shown in your terminal (usually `http://localhost:8501`).

> [!TIP]
> The classifier trains automatically from `data/support_tickets.csv` the first time it is needed. The fitted pipeline is saved under `models/`, so later launches start instantly.

---

## 🖥️ Using the app

| Page | What you can do |
|------|-----------------|
| **Overview** | See session KPIs, supported categories and the processing workflow |
| **Analyze Ticket** | Classify a single message or upload a CSV for bulk processing |
| **Ticket Management** | Search, filter and download analyzed tickets |
| **Analytics** | Explore category, priority, sentiment, department and confidence charts |
| **Model Evaluation** | Run a stratified holdout evaluation and view the classification report |

> [!NOTE]
> Each new analysis or CSV upload **replaces** the previous session data. Tick **Keep previous tickets** on the Analyze Ticket page if you want new tickets added to the existing ones instead.

---

## 📄 CSV upload format

The upload file must contain a **`text`** column. Any other columns are optional and ignored by the prediction flow.

```csv
text
"My payment was charged twice."
"The application crashes after opening."
"Where is my delivery?"
```

---

## 🧪 Model evaluation

The **Model Evaluation** page creates a stratified train/test split and reports:

- ✅ Accuracy
- 🎯 Precision
- 🔁 Recall
- ⚖️ F1-score

> [!WARNING]
> The included dataset is a small demonstration set. For meaningful performance claims, replace it with a larger, representative and correctly labelled dataset, and evaluate on unseen real-world examples.

---

## 🛡️ Responsible use

- Predictions are **recommendations, not final decisions**.
- Human support staff should review uncertain or high-impact cases.
- The sample data and the rule-based priority and sentiment components are **educational baselines**.
- Before any production use, add validation, monitoring, privacy controls and a security review.

---

## 🗺️ Roadmap

- [ ] Ticket assignment history and status tracking
- [ ] Agent feedback loop to improve training labels
- [ ] Confidence thresholds and a manual-review queue
- [ ] Multilingual ticket support
- [ ] Model comparison (Naive Bayes, Logistic Regression, Linear SVM)
- [ ] Persistent database such as SQLite or PostgreSQL

---

<div align="center">

**Built By smruthi using Python, scikit-learn and Streamlit** 💙


</div>
