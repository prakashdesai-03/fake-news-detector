# AI Fake News & Deepfake-Text Detector with Explanation

An explainable NLP & lightweight Generative-AI awareness web application built with **Python, Scikit-learn, LIME, Plotly, Seaborn, Three.js, and Streamlit**.

Paste any news headline or article to:
1. Classify it as **REAL** or **FAKE** with a confidence percentage.
2. See **WHY** using **LIME** word-level color highlights (red = pushes toward FAKE, green = pushes toward REAL) and a contribution bar chart.
3. Estimate whether the text looks **AI-generated or human-written** using 5 explainable stylometric heuristics *(clearly labeled as an estimate, not a guarantee)*.
4. View a glowing **final verdict card** (e.g., `"Likely FAKE · 91% confidence · Text looks AI-generated (68%)"`) and export results as **CSV** or **TXT**.

---

## Features & Pages

- **🏠 Home / Analyzer**: Interactive 3D animated Three.js hero banner (with pure CSS 3D fallback if offline/no WebGL), dark glassmorphism cards with 3D tilt-hover, sample-text buttons, input validation, animated verdict card with count-up stats, Plotly gauges, LIME highlights & bar chart, AI-text heuristic breakdown, and CSV/TXT downloads.
- **📊 Model Insights**: Interactive model comparison table & grouped chart, confusion matrix heatmap, ROC curves, top FAKE/REAL indicator n-grams, 5-fold cross-validation breakdown, and data-leakage audit.
- **🗂️ Dataset Explorer**: Class balance chart, article word-length histogram, top frequent words per class, and searchable sample rows.
- **ℹ️ About & Ethics**: Problem statement, pipeline overview, known limitations, and responsible-AI disclaimer.

---

## Dataset & Real Evaluation Results

- **Source**: Public `fake_or_real_news.csv` dataset (George McIntire benchmark), cleaned to remove nulls, duplicates, short fragments, and publisher wire-service leakage tags (e.g., `(Reuters) -`, `AP`, image credits).
- **Cleaned File**: `dataset.csv` — **3,074 unique articles** (`9.27 MB`, well under GitHub's 25 MB limit)
- **Class Balance**: **1,530 REAL (0)** / **1,544 FAKE (1)** (49.8% / 50.2%)
- **Split & Features**: Stratified 80/20 split (`random_state=42`), TF-IDF unigrams + bigrams (`max_features=20,000`, `sublinear_tf=True`, `min_df=2`).

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **⭐ Logistic Regression** | **90.73%** | **89.13%** | **92.88%** | **90.97%** | **0.9745** |
| Multinomial Naive Bayes | 89.76% | 88.92% | 90.94% | 89.92% | 0.9669 |
| Random Forest | 87.32% | 87.62% | 87.06% | 87.34% | 0.9511 |

- **5-Fold Stratified Cross-Validation (Logistic Regression, leak-free `Pipeline`)**:
  **91.31% ± 1.64% Accuracy** | **91.53% ± 1.60% F1 Score**

---

## Screenshots

| Home / Analyzer (3D Hero) | REAL Prediction & LIME |
| :---: | :---: |
| ![Home](assets/screenshots/home_analyzer.png) | ![Real](assets/screenshots/real_prediction.png) |

| FAKE Prediction & LIME | AI-Generated Text Score Panel |
| :---: | :---: |
| ![Fake](assets/screenshots/fake_prediction.png) | ![AI Score](assets/screenshots/ai_score_panel.png) |

| Model Insights | Dataset Explorer |
| :---: | :---: |
| ![Insights](assets/screenshots/model_insights.png) | ![Dataset](assets/screenshots/dataset_explorer.png) |

---

## Folder Structure

```text
fake-news-detector/
├── app.py                  # Streamlit web application
├── train_model.py          # Dataset prep, training, CV, leakage audit & chart export
├── generate_report.py      # ReportLab generator for Project_Report.pdf
├── dataset.csv             # Cleaned balanced dataset (text,label | 9.27 MB)
├── requirements.txt        # Compatible Python dependencies
├── Project_Report.pdf      # Complete submission report with real UI screenshots
├── README.md               # Setup, usage & GitHub submission guide
├── VIVA_NOTES.md           # Plain-English viva notes + 15 Q&A
├── .gitignore
├── models/
│   ├── model.pkl           # Best trained classifier (Logistic Regression)
│   ├── vectorizer.pkl      # Fitted TF-IDF vectorizer
│   └── metrics.json        # Evaluation metrics, ROC curves & leakage audit
└── assets/
    ├── style.css           # Dark futuristic 3D glassmorphism stylesheet
    ├── charts/             # Static Matplotlib/Seaborn evaluation charts
    └── screenshots/        # Real captured screenshots of the running app
```

---

## How to Install & Run Locally

### 1. Create & Activate Virtual Environment
```powershell
# Windows (PowerShell)
cd fake-news-detector
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(If `scikit-image` downloads slowly on your network, install `lime` without optional image deps: `pip install lime==0.2.0.1 --no-deps`.)*

### 3. Run the Streamlit App (No Retraining Needed!)
```bash
streamlit run app.py
```
The pre-trained models inside `models/` are loaded automatically. Open the local URL shown in your terminal (usually `http://localhost:8501`).

### 4. Optional: Retrain Models or Regenerate PDF Report
```bash
python train_model.py
python generate_report.py
```

---

## Uploading Your Own Full Kaggle Dataset (Optional)
To train on the larger Kaggle **Fake and Real News Dataset** (`Fake.csv` + `True.csv`):
1. Merge both CSVs into `raw_dataset.csv` with columns `title,text,label` (`REAL`/`FAKE` or `0`/`1`).
2. Delete `dataset.csv` and run `python train_model.py`. The script automatically strips `(Reuters) -` leakage tags, removes duplicates, balances classes, and keeps `dataset.csv` under 25 MB for GitHub.

---

## Upload to GitHub (Public Repository)

1. Sign in to [GitHub](https://github.com) and click **New repository**.
2. Name it `fake-news-detector`, set visibility to **Public**, leave README unchecked, and click **Create repository**.
3. Run these commands inside `fake-news-detector/`:
   ```bash
   git init
   git add app.py train_model.py generate_report.py dataset.csv requirements.txt Project_Report.pdf README.md VIVA_NOTES.md .gitignore models/ assets/
   git commit -m "Initial commit: AI Fake News & Deepfake-Text Detector"
   git branch -M main
   git remote add origin https://github.com/prakashdesai-03/fake-news-detector.git
   git push -u origin main
   ```
4. Refresh GitHub in your browser, verify all four mandatory files (`app.py`, `dataset.csv`, `requirements.txt`, `Project_Report.pdf`) are visible and the repository is **Public**, and copy the repository URL for submission.

---

## Ethics Disclaimer
This tool assists human media literacy and fact-checking; **it does not replace independent verification** against reputable primary sources.
