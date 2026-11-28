# Smart Support Ticket Classification & Routing System

**SupportIQ** is an end-to-end NLP and machine-learning application that classifies customer support tickets, estimates priority, analyzes basic sentiment, and recommends a support department.

> This project intentionally does **not** use Transformers, large language models, or generative AI APIs.

## Features

- Single-ticket analysis and bulk CSV upload
- Ticket category prediction with TF-IDF + Logistic Regression
- Priority estimation using transparent keyword rules
- Lightweight lexicon-based sentiment estimation
- Rule-based department routing
- Ticket management with category, priority and sentiment filters
- Plotly analytics dashboard
- CSV export
- Holdout model evaluation with accuracy, precision, recall and F1-score

## Technology stack

- Python, Pandas, NumPy
- Scikit-learn: `TfidfVectorizer`, `LogisticRegression`
- Streamlit
- Plotly
- Joblib

## Categories

1. Account Access
2. Billing
3. Technical Support
4. Order and Delivery
5. General Enquiry
6. Security

## Project structure

```text
Smart-Support-Ticket-System/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── support_tickets.csv
├── models/                 # Model file is created automatically
├── modules/
│   ├── preprocessing.py
│   ├── classification.py
│   ├── priority_detection.py
│   ├── sentiment_analysis.py
│   └── ticket_routing.py
└── utils/
    └── visualizations.py
```

## Run locally

### 1. Create and activate a virtual environment

**Windows PowerShell**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the application

```bash
python -m streamlit run app.py
```

The classifier is trained automatically from `data/support_tickets.csv` the first time it is needed. Its fitted pipeline is saved under `models/`.

## CSV upload format

The upload file must contain a `text` column. Other columns are optional and are ignored by the prediction flow.

```csv
text
"My payment was charged twice."
"The application crashes after opening."
"Where is my delivery?"
```

## Model approach

Ticket text is normalized and converted to TF-IDF features using unigrams and bigrams. A Logistic Regression classifier predicts one of the six ticket categories. The pipeline is trained using the included labelled sample dataset.

Priority and sentiment are intentionally implemented as transparent baseline rules rather than presented as trained ML models. Routing maps the predicted category to a department.

## Evaluation

The Model Evaluation page creates a stratified train/test split and reports accuracy, precision, recall and F1-score. The included dataset is a small demonstration dataset. For meaningful performance claims, replace it with a larger, representative, correctly labelled dataset and evaluate on unseen real-world examples.

## Responsible use

Predictions are recommendations, not final decisions. Human support staff should review uncertain or high-impact cases. The included sample data and rule-based priority/sentiment components are educational baselines and should not be used as a production service without validation, monitoring, privacy controls and security review.

## Future enhancements

- Add ticket assignment history and status tracking
- Add agent feedback to improve training labels
- Add confidence thresholds and a manual-review queue
- Add multilingual ticket support
- Add model comparison (Naive Bayes, Logistic Regression, Linear SVM)
- Add a persistent database such as SQLite or PostgreSQL
