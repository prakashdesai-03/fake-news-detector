# Viva Preparation Notes — AI Fake News & Deepfake-Text Detector

Use these notes to confidently explain every part of your project during your college viva / evaluation.

---

## 1. Plain-English Overview of Every File

| File | What It Does |
| :--- | :--- |
| `train_model.py` | Cleans the dataset (removes URLs, HTML, wire tags like `(Reuters) -`, stopwords), converts text to TF-IDF vectors, trains & compares 3 ML models (Logistic Regression, Multinomial Naive Bayes, Random Forest), runs 5-fold cross-validation on the winner, audits data leakage, saves `models/model.pkl`, `models/vectorizer.pkl`, `models/metrics.json`, and creates report charts in `assets/charts/`. |
| `app.py` | The interactive Streamlit web application with 4 pages (**Home / Analyzer**, **Model Insights**, **Dataset Explorer**, **About & Ethics**), 3D animated Three.js hero banner (with CSS 3D fallback), LIME word-level explanations, stylometric AI-text estimator, gauges, validation, and CSV/TXT downloads. |
| `assets/style.css` | Custom dark futuristic glassmorphism CSS: neon cyan/purple/magenta accents, 3D tilt-hover cards, animated gradient borders, pulsing Analyze button, progress bars, and Orbitron/Poppins Google Fonts. |
| `dataset.csv` | Cleaned, balanced public news dataset with two columns: `text` and `label` (`0 = REAL`, `1 = FAKE`), kept under 25 MB for GitHub. |
| `models/model.pkl` & `vectorizer.pkl` | Saved best trained model and TF-IDF vectorizer so the app launches instantly without retraining every time. |
| `models/metrics.json` | Exact evaluation metrics, confusion matrices, ROC curve points, 5-fold CV results, top indicator n-grams, and leakage audit counts. |
| `generate_report.py` | Generates `Project_Report.pdf` using ReportLab directly from real metrics, charts, and real app screenshots. |
| `requirements.txt` | Lists all Python libraries and versions needed to run the project. |
| `Project_Report.pdf` | Clean, submission-ready PDF report containing project overview, dataset description, methodology, evaluation metrics, and real UI screenshots. |
| `README.md` | Project overview, installation steps, run commands, folder structure, and GitHub upload guide. |

---

## 2. Major Functions Explained Simply

- **`strip_leakage(text)`**: Removes publisher signatures like `(Reuters) -`, `Associated Press`, `Featured Image via`, and datelines so the model cannot "cheat" by memorizing news agency names.
- **`clean_text(text, lemmatize=False)`**: Lowercases text, strips URLs, HTML tags, and punctuation, and removes common stopwords (`the`, `is`, `and`, ...). Optional lemmatization reduces words like *running* → *run*.
- **`prepare_dataset()`**: Combines headline + body text, maps labels to `0 = REAL, 1 = FAKE`, removes nulls/duplicates/very short entries, strips leakage, and saves `dataset.csv` under 25 MB.
- **`train_and_evaluate(df)`**: Splits data 80/20 (stratified so both classes keep the same ratio), fits TF-IDF on training data **only**, trains 3 classifiers, selects the best by F1 score, runs leak-free 5-fold CV using a scikit-learn `Pipeline`, and saves artifacts + charts.
- **`predict_news(text, model, vectorizer)`**: Cleans input text, transforms it with the saved TF-IDF vectorizer, and outputs `REAL`/`FAKE` plus probabilities.
- **`explain_prediction(text, model, vectorizer)`**: Uses **LIME** to perturb the input article and measure each word's exact push toward `FAKE` (red) or `REAL` (green). Falls back to exact `TF-IDF × coefficient` contributions if LIME is unavailable.
- **`ai_text_score(text)`**: Computes an explainable **0–100% estimate** of whether text looks AI-generated using 5 stylometric cues: sentence-length burstiness, vocabulary richness (TTR), bigram/starter repetition, punctuation expressiveness, and predictability/LLM-transition phrasing.
- **`render_3d_hero()`**: Embeds a lightweight Three.js wireframe globe + particle field with mouse parallax inside Streamlit, automatically falling back to a pure CSS 3D spinning cube if WebGL/CDN is blocked offline.

---

## 3. Core ML & NLP Concepts in Simple Words

- **TF-IDF (Term Frequency – Inverse Document Frequency)**: Turns text into numbers by giving higher scores to words/bigrams that appear often in *one* article (high TF) but rarely across *all* articles (high IDF). Common words like *"the"* get low weight; distinctive phrases like *"secret plot"* or *"central bank"* get high weight. We use **unigrams + bigrams** (single words + 2-word pairs), capped at **20,000** features.
- **Logistic Regression**: Despite the name, it is a linear **classifier**. It learns one positive or negative weight per TF-IDF feature, adds them up, and passes the sum through a sigmoid function to produce a probability between 0 and 1. It works remarkably well on sparse text data.
- **Multinomial Naive Bayes**: Uses Bayes' theorem to estimate the probability of `FAKE` or `REAL` given word frequencies, assuming words are conditionally independent ("naive"). Very fast baseline for text classification.
- **Random Forest**: Builds 200 decision trees on random subsets of training data and features, then takes a majority vote. Great at capturing non-linear combinations, though usually slower and sometimes slightly weaker than linear models on very high-dimensional sparse TF-IDF vectors.
- **Confusion Matrix**: A 2×2 table comparing **Actual** vs. **Predicted** labels:
  - **TN (True Negative)**: Real article correctly predicted REAL.
  - **FP (False Positive)**: Real article wrongly flagged FAKE.
  - **FN (False Negative)**: Fake article wrongly called REAL.
  - **TP (True Positive)**: Fake article correctly caught as FAKE.
- **Precision vs. Recall vs. F1**:
  - **Precision** = `TP / (TP + FP)` → *"When the model says FAKE, how often is it right?"*
  - **Recall** = `TP / (TP + FN)` → *"Out of all actual FAKE articles, how many did we catch?"*
  - **F1 Score** = Harmonic mean of Precision & Recall — ideal single metric when balancing both errors.
- **ROC Curve & AUC**: Plots True Positive Rate vs. False Positive Rate across all probability thresholds. **AUC = 0.5** is random guessing; **AUC close to 1.0** means strong separation between classes.
- **LIME (Local Interpretable Model-agnostic Explanations)**: Explains a *single* prediction by hiding/removing random subsets of words, observing how the predicted probability changes, and fitting a simple weighted linear model around that article. Positive weight = pushes toward **FAKE**; negative weight = pushes toward **REAL**.
- **Data Leakage**: When a model accidentally learns a shortcut that won't exist in the real world — e.g. `(Reuters) -` appearing only in real news, or fitting TF-IDF on the whole dataset *before* splitting train/test.

---

## 4. 15 Likely Viva Questions & Short Answers

1. **Why did you choose TF-IDF instead of simple Bag of Words?**
   Bag of Words counts raw frequency, letting common filler words dominate. TF-IDF down-weights words that appear in almost every document and boosts discriminative terms and bigrams.
2. **Why did you include bigrams (`ngram_range=(1, 2)`)?**
   Single words lose short context. Phrases like `"mainstream media"`, `"fake news"`, or `"federal reserve"` carry stronger meaning than individual words alone.
3. **Why did you use a stratified 80/20 split?**
   Stratification guarantees both the training set and test set keep the exact same REAL/FAKE class ratio, preventing biased evaluation.
4. **Why do you run 5-fold cross-validation inside a `Pipeline`?**
   So TF-IDF is refitted from scratch inside every fold using only that fold's training split — preventing subtle vocabulary leakage and proving the score is stable, not lucky.
5. **What is data leakage, and how did you prevent it?**
   Leakage occurs when unrealistic clues (like publisher wire tags `(Reuters) -`) inflate accuracy. We stripped those patterns with regex before saving `dataset.csv`, audited residual mentions, and split data before fitting TF-IDF.
6. **Which model performed best and why?**
   Linear models like Logistic Regression typically excel on high-dimensional sparse TF-IDF vectors (up to 20,000 features) because they generalize cleanly with L2 regularization and produce well-calibrated probabilities.
7. **How does your LIME explainer handle a prediction?**
   It creates 250 perturbed copies of the pasted article, asks the model for `P(FAKE)` on each copy, and fits a local linear model to highlight which words pushed the score toward FAKE (red) or REAL (green).
8. **What happens if LIME fails or is slow?**
   The app automatically falls back to exact linear feature contributions (`TF-IDF value × model coefficient`), so users always receive an explanation.
9. **Can your system detect whether an article is truly factually accurate?**
   No. It analyzes *linguistic and statistical patterns* associated with fake vs. real news in the training data — it does not verify facts against live databases or primary sources.
10. **How does the AI-generated text (deepfake-text) checker work?**
    It blends 5 explainable stylometric heuristics: sentence-length uniformity (burstiness), vocabulary richness (TTR), bigram/starter repetition, punctuation expressiveness, and predictability/LLM transition phrases. It is clearly labeled as an *estimate*, not a guarantee.
11. **Why did you show "UNCERTAIN" when confidence is below 60%?**
    When `P(FAKE)` is close to 50% (e.g., 54%), the model is guessing narrowly. Showing an amber "UNCERTAIN" verdict is more honest and responsible than issuing a confident red/green label.
12. **Why do you use `@st.cache_resource` in Streamlit?**
    Streamlit reruns the Python script on every click. Caching keeps `model.pkl` and `vectorizer.pkl` in memory so predictions take milliseconds instead of reloading from disk each time.
13. **Does the app work offline?**
    Yes — all ML inference, LIME explanations, AI-text heuristics, Plotly charts, and the CSS 3D hero fallback run 100% offline with zero API keys. Only Google Fonts and Three.js CDN enhance visuals when internet is available.
14. **What are the biggest limitations of this project?**
    Topic/time drift from historical news data, inability to verify brand-new real-world facts, reduced accuracy on very short headlines or satire, and heuristic limits of stylometric AI-text detection.
15. **How would you improve this project in the future?**
    Fine-tune a transformer model (DistilBERT/DeBERTa), add retrieval-augmented fact-checking (RAG) against verified news sources, expand to multilingual news, and include modern LLM-generated misinformation datasets.

---

## 5. Quick Reminder on Responsible Use
Always emphasize in your presentation that **AI assists fact-checking; it never replaces human judgment or trusted primary sources.**
