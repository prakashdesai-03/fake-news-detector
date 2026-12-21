"""
Generate `Project_Report.pdf` using ReportLab from REAL training metrics,
evaluation charts (`assets/charts/`), and live Streamlit UI screenshots
(`assets/screenshots/`).

Run after `train_model.py` and screenshot capture:
    python generate_report.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
CHARTS_DIR = BASE_DIR / "assets" / "charts"
SHOTS_DIR = BASE_DIR / "assets" / "screenshots"
OUTPUT_PDF = BASE_DIR / "Project_Report.pdf"

# Brand palette (print-friendly light paper with dark navy / cyan / purple accents)
NAVY = colors.HexColor("#0B1433")
CYAN = colors.HexColor("#008FA8")
PURPLE = colors.HexColor("#6D28D9")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748B")
LIGHT_BG = colors.HexColor("#F1F5F9")
SOFT_CYAN = colors.HexColor("#E0F7FA")
SOFT_AMBER = colors.HexColor("#FEF3C7")
BORDER = colors.HexColor("#CBD5E1")
GREEN = colors.HexColor("#059669")
RED = colors.HexColor("#DC2626")

PAGE_W, PAGE_H = A4
CONTENT_W = PAGE_W - 1.2 * inch


def _draw_header_footer(canvas, doc) -> None:
    """Draw subtle header and footer with page numbers on content pages (skip cover)."""
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(0.6 * inch, PAGE_H - 0.52 * inch, PAGE_W - 0.6 * inch, PAGE_H - 0.52 * inch)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(0.6 * inch, PAGE_H - 0.44 * inch, "AI Fake News & Deepfake-Text Detector with Explanation")
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawRightString(PAGE_W - 0.6 * inch, PAGE_H - 0.44 * inch, "Project Report")

    canvas.line(0.6 * inch, 0.55 * inch, PAGE_W - 0.6 * inch, 0.55 * inch)
    canvas.drawString(0.6 * inch, 0.37 * inch, "Student AI/ML Submission  ·  Built with Python, Scikit-learn, LIME & Streamlit")
    canvas.drawRightString(PAGE_W - 0.6 * inch, 0.37 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _fit_image(img_path: Path, max_w: float, max_h: float) -> Image:
    """Load an image preserving its exact aspect ratio within (max_w, max_h)."""
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    img = Image(str(img_path), width=iw * ratio, height=ih * ratio)
    img.hAlign = "CENTER"
    return img


def _build_styles():
    base = getSampleStyleSheet()
    return {
        "cover_badge": ParagraphStyle(
            "cover_badge", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10,
            textColor=CYAN, alignment=TA_CENTER, spaceAfter=14, letterSpacing=1.2,
        ),
        "cover_title": ParagraphStyle(
            "cover_title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=25,
            leading=31, textColor=NAVY, alignment=TA_CENTER, spaceAfter=12,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub", parent=base["Normal"], fontName="Helvetica", fontSize=12.5,
            leading=18, textColor=SLATE, alignment=TA_CENTER, spaceAfter=28,
        ),
        "h1": ParagraphStyle(
            "h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=16,
            leading=20, textColor=NAVY, spaceBefore=6, spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=12,
            leading=16, textColor=CYAN, spaceBefore=10, spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"], fontName="Helvetica", fontSize=9.6,
            leading=14, textColor=SLATE, alignment=TA_JUSTIFY, spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "bullet", parent=base["Normal"], fontName="Helvetica", fontSize=9.1,
            leading=12.6, textColor=SLATE, leftIndent=14, spaceAfter=2.5,
        ),
        "caption": ParagraphStyle(
            "caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.3,
            leading=11, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10,
        ),
        "callout": ParagraphStyle(
            "callout", parent=base["Normal"], fontName="Helvetica", fontSize=9.0,
            leading=13, textColor=NAVY, spaceAfter=0,
        ),
        "cell": ParagraphStyle(
            "cell", parent=base["Normal"], fontName="Helvetica", fontSize=8.8,
            leading=11.5, textColor=SLATE,
        ),
        "cell_b": ParagraphStyle(
            "cell_b", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.8,
            leading=11.5, textColor=NAVY,
        ),
    }


def _callout(text: str, bg=SOFT_CYAN, border=CYAN, style=None) -> Table:
    tbl = Table([[Paragraph(text, style)]], colWidths=[CONTENT_W])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 3.2, border),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 11),
        ("RIGHTPADDING", (0, 0), (-1, -1), 11),
    ]))
    return tbl


def build_report() -> Path:
    """Assemble and save `Project_Report.pdf`."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError("models/metrics.json not found. Run train_model.py first.")

    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    ds = metrics["dataset"]
    best_name = metrics["best_model"]
    best_m = metrics["models"][best_name]
    cv = metrics["cross_validation"]
    s = _build_styles()

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.60 * inch,
        bottomMargin=0.60 * inch,
        title="AI Fake News & Deepfake-Text Detector with Explanation",
        author="[Your Full Name]",
    )

    story: List = []

    # ---------------- PAGE 1: COVER PAGE ----------------
    story.append(Spacer(1, 0.9 * inch))
    # Top accent bar
    bar = Table([[""]], colWidths=[CONTENT_W], rowHeights=[6])
    bar.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), NAVY)]))
    story.append(bar)
    bar2 = Table([[""]], colWidths=[CONTENT_W * 0.55], rowHeights=[3])
    bar2.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CYAN)]))
    story.append(bar2)
    story.append(Spacer(1, 0.55 * inch))

    story.append(Paragraph("COLLEGE AI / ML PROJECT SUBMISSION REPORT", s["cover_badge"]))
    story.append(Paragraph("AI Fake News &amp; Deepfake-Text<br/>Detector with Explanation", s["cover_title"]))
    story.append(Paragraph(
        "An Explainable Natural Language Processing Web Application Combining<br/>"
        "Credibility Classification, LIME Word Attribution, and AI-Text Stylometry",
        s["cover_sub"],
    ))

    # Highlight metrics strip on cover
    kpi_tbl = Table(
        [
            [
                Paragraph(f"<b>{best_m['accuracy']*100:.2f}%</b>", ParagraphStyle("k", alignment=TA_CENTER, fontSize=16, textColor=CYAN)),
                Paragraph(f"<b>{best_m['f1']*100:.2f}%</b>", ParagraphStyle("k", alignment=TA_CENTER, fontSize=16, textColor=PURPLE)),
                Paragraph(f"<b>{ds['rows']:,}</b>", ParagraphStyle("k", alignment=TA_CENTER, fontSize=16, textColor=GREEN)),
                Paragraph(f"<b>3 Models</b>", ParagraphStyle("k", alignment=TA_CENTER, fontSize=16, textColor=NAVY)),
            ],
            [
                Paragraph("Test Accuracy", ParagraphStyle("kl", alignment=TA_CENTER, fontSize=8.5, textColor=MUTED)),
                Paragraph("Best F1 Score", ParagraphStyle("kl", alignment=TA_CENTER, fontSize=8.5, textColor=MUTED)),
                Paragraph("Cleaned Articles", ParagraphStyle("kl", alignment=TA_CENTER, fontSize=8.5, textColor=MUTED)),
                Paragraph("Compared + 5-Fold CV", ParagraphStyle("kl", alignment=TA_CENTER, fontSize=8.5, textColor=MUTED)),
            ],
        ],
        colWidths=[CONTENT_W / 4] * 4,
    )
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 12),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 10),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.85 * inch))

    meta_tbl = Table(
        [
            ["Submitted By", "[Your Full Name — Replace Before Final Submission]"],
            ["Roll No. / ID", "[Your Roll Number / Student ID]"],
            ["Course / Dept.", "[Your Program / Department Name]"],
            ["Category", "Machine Learning / NLP with Generative-AI Awareness"],
            ["Best Model", f"{best_name} (TF-IDF Unigrams + Bigrams, 20,000 features)"],
            ["Tech Stack", "Python, Scikit-learn, Pandas, LIME, Plotly, Seaborn, Streamlit"],
            ["Submission Date", datetime.now().strftime("%B %d, %Y")],
            ["GitHub Repo", "https://github.com/prakashdesai-03/fake-news-detector"],
        ],
        colWidths=[1.65 * inch, CONTENT_W - 1.65 * inch],
    )
    meta_tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.6),
        ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
        ("TEXTCOLOR", (1, 0), (1, -1), SLATE),
        ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.white, LIGHT_BG]),
        ("BOX", (0, 0), (-1, -1), 0.8, BORDER),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 7.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(meta_tbl)
    story.append(Spacer(1, 0.85 * inch))
    story.append(Paragraph(
        "<i>Note: All metrics, charts, and interface screenshots in this report were produced by running the actual project pipeline.</i>",
        ParagraphStyle("fn", fontSize=8.5, textColor=MUTED, alignment=TA_CENTER),
    ))
    story.append(PageBreak())

    # ---------------- PAGE 2: PROJECT OVERVIEW ----------------
    story.append(Paragraph("1. Project Overview", s["h1"]))
    story.append(Paragraph("1.1 Problem Statement", s["h2"]))
    story.append(Paragraph(
        "The rapid spread of online misinformation and the growing fluency of generative-AI writing tools "
        "make it difficult for everyday readers and students to judge whether a news article is credible or "
        "synthetic. Conventional black-box fake-news classifiers output only a label such as 'FAKE' or 'REAL' "
        "without revealing which words drove the prediction, leaving users unable to verify or trust the output.",
        s["body"],
    ))

    story.append(Paragraph("1.2 Project Objectives", s["h2"]))
    for obj in [
        "Build a complete, offline-capable Streamlit web application that classifies pasted news headlines or articles as <b>REAL</b> or <b>FAKE</b> with a calibrated probability confidence percentage.",
        "Provide transparent <b>word-level explainability</b> using LIME (Local Interpretable Model-agnostic Explanations) with inline color highlighting (red = FAKE, green = REAL) and a contribution bar chart.",
        "Estimate whether the writing style looks <b>AI-generated or human-written</b> using five simple, interpretable stylometric heuristics (sentence-length variance, vocabulary richness, repetition, punctuation uniformity, and perplexity/AI-phrase predictability).",
        "Present a unified final verdict card combining credibility, confidence, and the AI-text estimate alongside exportable CSV/TXT reports.",
        "Compare three machine learning models rigorously using a stratified 80/20 split, confusion matrix, ROC curves, 5-fold cross-validation, and an explicit data-leakage audit.",
    ]:
        story.append(Paragraph(f"• {obj}", s["bullet"]))

    story.append(Paragraph("1.3 Why This Project Matters", s["h2"]))
    story.append(Paragraph(
        "Misinformation affects public health, elections, financial decisions, and campus discourse. Pairing "
        "predictive accuracy with <b>Explainable AI (XAI)</b> empowers readers to think critically rather than "
        "blindly trust an automated label. Adding lightweight generative-AI awareness prepares students to engage "
        "responsibly with synthetic media—while clearly communicating that automated tools assist human judgment "
        "and never replace independent fact-checking.",
        s["body"],
    ))

    story.append(Paragraph("1.4 End-to-End System Architecture", s["h2"]))
    arch_tbl = Table(
        [
            [Paragraph("<b>1. Input &amp; Validation</b>", s["cell_b"]),
             Paragraph("<b>2. Preprocessing</b>", s["cell_b"]),
             Paragraph("<b>3. Vectorization</b>", s["cell_b"]),
             Paragraph("<b>4. Inference &amp; XAI</b>", s["cell_b"])],
            [Paragraph("User pastes headline/article; checks min. 10 words / 45 chars.", s["cell"]),
             Paragraph("Strip URLs, HTML, wire tags, punctuation &amp; stopwords.", s["cell"]),
             Paragraph("TF-IDF unigrams + bigrams (max 20,000, sublinear TF).", s["cell"]),
             Paragraph(f"{best_name} + LIME word weights + AI stylometry.", s["cell"])],
        ],
        colWidths=[CONTENT_W / 4] * 4,
    )
    arch_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SOFT_CYAN),
        ("BACKGROUND", (0, 1), (-1, 1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.8, CYAN),
        ("INNERGRID", (0, 0), (-1, -1), 0.6, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(arch_tbl)
    story.append(Spacer(1, 0.14 * inch))

    story.append(Paragraph("1.5 Mandatory Deliverables Summary", s["h2"]))
    deliv_tbl = Table(
        [
            ["Deliverable", "Filename", "Description"],
            ["1. Source Code", "app.py, train_model.py", "Complete Streamlit app, training script, and report generator"],
            ["2. Dataset", "dataset.csv", f"Cleaned & balanced public news dataset ({ds['rows']:,} rows, {ds['size_mb']:.2f} MB)"],
            ["3. Requirements", "requirements.txt", "Pinned compatible Python libraries verified in clean venv"],
            ["4. Project Report", "Project_Report.pdf", "This report with methodology, real metrics, and live screenshots"],
            ["Extras", "models/, README.md, VIVA_NOTES.md", "Pre-trained model artifacts, setup guide, and viva prep notes"],
        ],
        colWidths=[1.35 * inch, 1.85 * inch, CONTENT_W - 3.2 * inch],
    )
    deliv_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(deliv_tbl)
    story.append(Spacer(1, 0.08 * inch))
    story.append(_callout(
        "<b>Ethics &amp; Scope Statement:</b> Predictions reflect statistical writing patterns learned from a historical "
        "news corpus, not live fact verification. This tool assists human review and does not replace authoritative journalism "
        "or independent fact-checking.",
        bg=SOFT_AMBER, border=colors.HexColor("#D97706"), style=s["callout"],
    ))
    story.append(PageBreak())

    # ---------------- PAGE 3: DATASET DESCRIPTION ----------------
    story.append(Paragraph("2. Dataset Description &amp; Leakage Prevention", s["h1"]))
    story.append(Paragraph(
        "The project uses the publicly available <b>Fake and Real News Dataset</b> "
        "(<code>fake_or_real_news.csv</code>, originally compiled by George McIntire and widely mirrored for NLP research). "
        "Each row contains a news article combining headline and body text, labeled as <b>REAL (0)</b> or <b>FAKE (1)</b>. "
        "After cleaning, deduplicating, stripping wire-service signatures, and capping article length to stay well below "
        "GitHub's 25 MB upload limit, the final <code>dataset.csv</code> is compact, balanced, and ready for reproducible training.",
        s["body"],
    ))

    ds_tbl = Table(
        [
            ["Property", "Value"],
            ["Columns", "text, label (0 = REAL, 1 = FAKE)"],
            ["Total Cleaned Rows", f"{ds['rows']:,} unique articles (duplicates & nulls removed)"],
            ["REAL Articles (label = 0)", f"{ds['real_count']:,} ({ds['real_count']/ds['rows']*100:.1f}%)"],
            ["FAKE Articles (label = 1)", f"{ds['fake_count']:,} ({ds['fake_count']/ds['rows']*100:.1f}%)"],
            ["Train / Test Split", f"{ds['train_size']:,} train / {ds['test_size']:,} test (80/20 stratified, random_state=42)"],
            ["Average / Median Length", f"{ds['avg_words']:.1f} words mean / {ds['median_words']:.0f} words median"],
            ["CSV File Size", f"{ds['size_mb']:.2f} MB (well under the 25 MB GitHub limit)"],
        ],
        colWidths=[2.1 * inch, CONTENT_W - 2.1 * inch],
    )
    ds_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.0),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(ds_tbl)
    story.append(Spacer(1, 0.14 * inch))

    cd_img = CHARTS_DIR / "class_distribution.png"
    if cd_img.exists():
        story.append(_fit_image(cd_img, CONTENT_W * 0.62, 2.05 * inch))
        story.append(Paragraph("Figure 1: Balanced class distribution in the cleaned dataset.csv (0 = REAL, 1 = FAKE).", s["caption"]))

    story.append(Paragraph("2.1 Data Leakage Investigation &amp; Mitigation", s["h2"]))
    story.append(Paragraph(
        "Many student fake-news projects report suspiciously high accuracy (~99.5%+) simply because models memorize "
        "publisher tags such as <code>(Reuters) -</code>, <code>Associated Press</code>, or boilerplate lines like "
        "<code>Featured Image via</code> and <code>21st Century Wire</code>. To prevent shortcut learning, "
        "<code>train_model.py</code> applies regex-based leakage stripping before saving <code>dataset.csv</code> "
        "and audits residual mentions of major wire/outlet tokens. Additionally, 5-fold cross-validation wraps TF-IDF "
        "inside a scikit-learn <code>Pipeline</code> so the vocabulary is refit inside every fold—eliminating train-test leakage.",
        s["body"],
    ))

    leak_audit = metrics.get("leakage_audit", {})
    if leak_audit:
        l_rows = [["Audited Token", "REAL Articles", "FAKE Articles"]] + [
            [tok, str(vals["real"]), str(vals["fake"])] for tok, vals in list(leak_audit.items())[:6]
        ]
        lt = Table(l_rows, colWidths=[2.2 * inch, 1.3 * inch, 1.3 * inch], hAlign="CENTER")
        lt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), CYAN),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]))
        story.append(Spacer(1, 0.04 * inch))
        story.append(lt)
        story.append(Paragraph("Table 1: Residual outlet references inside article bodies after stripping wire/dateline leakage tags.", s["caption"]))
    story.append(PageBreak())

    # ---------------- PAGE 4: METHODOLOGY ----------------
    story.append(Paragraph("3. Methodology", s["h1"]))

    story.append(Paragraph("3.1 Text Preprocessing Pipeline", s["h2"]))
    for step in [
        "<b>Leakage Stripping:</b> Removes wire tags (<code>(Reuters) -</code>, <code>AP</code>), datelines, image credits, and social call-to-action footers.",
        "<b>Normalization:</b> Lowercases all text and removes URLs (<code>http://...</code>, <code>www...</code>) and HTML tags.",
        "<b>Filtering:</b> Strips punctuation, digits, and special characters; drops tokens of length ≤ 2.",
        "<b>Stopword Removal:</b> Removes common English stopwords (via NLTK stopwords when downloaded, with a built-in offline fallback list). Optional WordNet lemmatization is supported via <code>clean_text(..., lemmatize=True)</code>.",
    ]:
        story.append(Paragraph(f"• {step}", s["bullet"]))

    story.append(Paragraph("3.2 Feature Extraction (TF-IDF)", s["h2"]))
    story.append(Paragraph(
        "Cleaned articles are converted into numerical vectors using <b>Term Frequency–Inverse Document Frequency "
        "(TF-IDF)</b> with <code>ngram_range=(1, 2)</code>, <code>max_features=20,000</code>, <code>min_df=2</code>, "
        "and <code>sublinear_tf=True</code>. Including bigrams allows the model to capture two-word expressions "
        "(e.g., <i>'breaking news'</i>, <i>'officials said'</i>, <i>'mainstream media'</i>) rather than only isolated words. "
        f"The final vocabulary size learned on the training split is <b>{ds['vocab_size']:,}</b> n-grams.",
        s["body"],
    ))

    story.append(Paragraph("3.3 Classifiers Compared", s["h2"]))
    model_desc = Table(
        [
            ["Classifier", "Key Hyperparameters", "Strength"],
            ["Logistic Regression", "C=2.0, max_iter=1000, random_state=42", "Strong linear baseline for high-dimensional sparse TF-IDF text; well-calibrated probabilities."],
            ["Multinomial Naive Bayes", "alpha=0.2 (Laplace smoothing)", "Extremely fast probabilistic text model; excels with word-frequency features."],
            ["Random Forest", "n_estimators=200, random_state=42", "Non-linear ensemble of decision trees capturing feature interactions."],
        ],
        colWidths=[1.7 * inch, 2.0 * inch, CONTENT_W - 3.7 * inch],
    )
    model_desc.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.6),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(model_desc)

    story.append(Paragraph("3.4 Explainability with LIME", s["h2"]))
    story.append(Paragraph(
        "To make every prediction interpretable, the app uses <b>LIME (Local Interpretable Model-agnostic Explanations)</b>. "
        "LIME generates 250 perturbed versions of the submitted article by randomly masking words, queries the classifier's "
        "predicted probabilities on each perturbation, and fits a simple local linear surrogate around that article. "
        "Words with positive weights push the prediction toward <b>FAKE (red)</b>, while negative weights push toward "
        "<b>REAL (green)</b>. If LIME is ever unavailable, an exact TF-IDF × coefficient fallback ensures uninterrupted explanations.",
        s["body"],
    ))

    story.append(Paragraph("3.5 Explainable AI-Generated ('Deepfake-Text') Heuristic", s["h2"]))
    story.append(Paragraph(
        "Instead of a heavy, opaque LLM detector requiring GPUs or API keys, the app computes a transparent, "
        "weighted <b>stylometric estimate (0%–100%)</b> combining five linguistic signals:",
        s["body"],
    ))
    heur_tbl = Table(
        [
            ["Stylometric Feature", "Weight", "Intuition (Why It Signals AI vs. Human)"],
            ["Perplexity / AI-Phrase Predictability", "32%", "Measures Shannon word entropy plus density of common LLM transitions (e.g., 'furthermore', 'pivotal role', 'tapestry')."],
            ["Sentence-Length Variance (Burstiness)", "26%", "Humans mix punchy short sentences with long ones; LLMs tend to generate more uniform sentence lengths (lower CV)."],
            ["Vocabulary Richness (TTR)", "14%", "Type-Token Ratio compares unique words to total words relative to article length."],
            ["Repetition Score", "14%", "Tracks repeated bigrams and repeated sentence starters across the article."],
            ["Punctuation Uniformity", "14%", "Checks frequency of expressive human journalism punctuation (quotes, dashes, questions, parentheses)."],
        ],
        colWidths=[2.1 * inch, 0.7 * inch, CONTENT_W - 2.8 * inch],
    )
    heur_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(heur_tbl)
    story.append(Spacer(1, 0.08 * inch))
    story.append(_callout(
        "<b>Important Labeling:</b> Every UI screen clearly labels the deepfake-text output as an <b>estimate, not a guarantee</b>. "
        "It demonstrates generative-AI awareness cleanly and offline without requiring external LLM APIs.",
        bg=SOFT_CYAN, border=CYAN, style=s["callout"],
    ))
    story.append(PageBreak())

    # ---------------- PAGE 5: MODEL RESULTS & EVALUATION ----------------
    story.append(Paragraph("4. Model Evaluation Results", s["h1"]))
    story.append(Paragraph(
        f"All three classifiers were trained and evaluated on the identical 80/20 stratified test split "
        f"(<b>{ds['test_size']:,}</b> unseen articles). <b>{best_name}</b> achieved the strongest overall F1 score "
        f"(<b>{best_m['f1']*100:.2f}%</b>) and was automatically serialized to <code>models/model.pkl</code>.",
        s["body"],
    ))

    comp_rows = [["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]]
    for name, info in metrics["models"].items():
        tag = f"{name} ★" if name == best_name else name
        comp_rows.append([
            tag,
            f"{info['accuracy']*100:.2f}%",
            f"{info['precision']*100:.2f}%",
            f"{info['recall']*100:.2f}%",
            f"{info['f1']*100:.2f}%",
            f"{info['roc_auc']:.4f}",
        ])
    comp_tbl = Table(comp_rows, colWidths=[2.15 * inch, 0.9 * inch, 0.9 * inch, 0.85 * inch, 0.9 * inch, 0.9 * inch], hAlign="CENTER")
    comp_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.0),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6.5),
    ]))
    story.append(comp_tbl)
    story.append(Paragraph(f"Table 2: Held-out test-set comparison across all three models (★ = automatically selected best model).", s["caption"]))

    # 5-fold CV summary
    cv_rows = [["Fold", "Accuracy (%)", "F1 Score (%)"]]
    for i in range(cv["folds"]):
        cv_rows.append([f"Fold {i+1}", f"{cv['accuracy_folds'][i]*100:.2f}%", f"{cv['f1_folds'][i]*100:.2f}%"])
    cv_rows.append(["Mean ± Std", f"{cv['accuracy_mean']*100:.2f}% ± {cv['accuracy_std']*100:.2f}%",
                    f"{cv['f1_mean']*100:.2f}% ± {cv['f1_std']*100:.2f}%"])
    cv_tbl = Table(cv_rows, colWidths=[1.6 * inch, 1.8 * inch, 1.8 * inch], hAlign="CENTER")
    cv_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, -1), (-1, -1), SOFT_CYAN),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.6),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    story.append(cv_tbl)
    story.append(Paragraph(f"Table 3: 5-Fold Stratified Cross-Validation for {cv['model']} using a leak-free TF-IDF Pipeline.", s["caption"]))

    mc_img = CHARTS_DIR / "model_comparison.png"
    cm_img = CHARTS_DIR / "confusion_matrix.png"
    if mc_img.exists() and cm_img.exists():
        pair_tbl = Table(
            [[_fit_image(mc_img, CONTENT_W * 0.56, 2.5 * inch), _fit_image(cm_img, CONTENT_W * 0.40, 2.5 * inch)],
             [Paragraph("Figure 2: Model metric comparison.", s["caption"]),
              Paragraph(f"Figure 3: Confusion matrix ({best_name}).", s["caption"])]],
            colWidths=[CONTENT_W * 0.58, CONTENT_W * 0.42],
        )
        pair_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ]))
        story.append(Spacer(1, 0.08 * inch))
        story.append(pair_tbl)
    story.append(PageBreak())

    # ---------------- PAGE 6: ROC & TOP PREDICTIVE INDICATORS ----------------
    story.append(Paragraph("5. Diagnostic Charts &amp; Key Linguistic Features", s["h1"]))
    roc_img = CHARTS_DIR / "roc_curves.png"
    if roc_img.exists():
        story.append(_fit_image(roc_img, CONTENT_W * 0.86, 3.2 * inch))
        story.append(Paragraph("Figure 4: ROC curves comparing discriminative power (AUC) across all three models.", s["caption"]))

    ti_img = CHARTS_DIR / "top_indicators.png"
    if ti_img.exists():
        story.append(Spacer(1, 0.1 * inch))
        story.append(_fit_image(ti_img, CONTENT_W * 0.96, 3.2 * inch))
        story.append(Paragraph(f"Figure 5: Top predictive terms learned by {best_name} + TF-IDF for REAL vs. FAKE articles.", s["caption"]))

    story.append(Paragraph(
        "The ROC curves confirm strong separation well above random chance (0.50). Because wire-service leakage tags "
        "were stripped during preprocessing, the top predictive terms reflect genuine topical and stylistic patterns "
        "across mainstream journalism versus fabricated/sensationalist sources in the training corpus.",
        s["body"],
    ))
    story.append(PageBreak())

    # ---------------- PAGES 7–8: REAL APP SCREENSHOTS ----------------
    story.append(Paragraph("6. Working Application Screenshots", s["h1"]))
    story.append(Paragraph(
        "The screenshots below were captured directly from the live running Streamlit application "
        "(<code>streamlit run app.py</code>) — no mockups or synthetic images were used.",
        s["body"],
    ))

    shot_specs: List[Tuple[str, str]] = [
        ("home_analyzer.png", "Figure 6: Home / Analyzer page featuring the 3D animated Three.js hero banner, dark glassmorphism theme, sample buttons, and input panel."),
        ("real_prediction.png", "Figure 7: REAL news prediction with green-glow verdict card, count-up tiles, and confidence / AI-text gauges."),
        ("lime_explanation.png", "Figure 8: LIME explainability panel showing inline word highlighting (green = REAL, red = FAKE) and top contribution bar chart."),
        ("fake_prediction.png", "Figure 9: FAKE news prediction with red-glow verdict card, probability breakdown, and count-up statistics."),
        ("ai_score_panel.png", "Figure 10: Explainable AI-Generated Text Heuristic panel showing all five stylometric scores, detected LLM phrases, and disclaimer notice."),
        ("model_insights.png", "Figure 11: Model Insights page with interactive Plotly comparison table and grouped bar chart across all three classifiers."),
        ("dataset_explorer.png", "Figure 12: Dataset Explorer page showing class balance, word-length histogram, and top frequent words by class."),
    ]

    found_shots = [(SHOTS_DIR / fname, cap) for fname, cap in shot_specs if (SHOTS_DIR / fname).exists()]
    if not found_shots:
        story.append(_callout("Screenshots not yet captured in assets/screenshots/.", bg=SOFT_AMBER, border=RED, style=s["callout"]))
    else:
        # Page 7: Home + REAL prediction
        for spath, cap in found_shots[:2]:
            story.append(KeepTogether([
                _fit_image(spath, CONTENT_W * 0.94, 3.65 * inch),
                Paragraph(cap, s["caption"]),
                Spacer(1, 0.08 * inch),
            ]))
        story.append(PageBreak())
        # Page 8: LIME explanation + FAKE prediction
        for spath, cap in found_shots[2:4]:
            story.append(KeepTogether([
                _fit_image(spath, CONTENT_W * 0.94, 3.85 * inch),
                Paragraph(cap, s["caption"]),
                Spacer(1, 0.12 * inch),
            ]))
        story.append(PageBreak())
        # Page 9: AI-score panel + side-by-side Model Insights & Dataset Explorer
        if len(found_shots) > 4:
            story.append(_fit_image(found_shots[4][0], CONTENT_W * 0.94, 3.75 * inch))
            story.append(Paragraph(found_shots[4][1], s["caption"]))
            story.append(Spacer(1, 0.12 * inch))
        if len(found_shots) >= 7:
            row_tbl = Table(
                [[_fit_image(found_shots[5][0], CONTENT_W * 0.48, 2.65 * inch),
                  _fit_image(found_shots[6][0], CONTENT_W * 0.48, 2.65 * inch)],
                 [Paragraph(found_shots[5][1], s["caption"]),
                  Paragraph(found_shots[6][1], s["caption"])]],
                colWidths=[CONTENT_W * 0.50, CONTENT_W * 0.50],
            )
            row_tbl.setStyle(TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(row_tbl)

    # ---------------- FINAL PAGE: CONCLUSION & FUTURE SCOPE ----------------
    story.append(PageBreak())
    story.append(Paragraph("7. Conclusion, Limitations &amp; Future Scope", s["h1"]))
    story.append(Paragraph("7.1 Conclusion", s["h2"]))
    story.append(Paragraph(
        f"This project delivers a complete, working, and explainable <b>AI Fake News &amp; Deepfake-Text Detector</b> "
        f"that runs fully offline after installation. On a cleaned, balanced dataset of <b>{ds['rows']:,}</b> real-world "
        f"news articles, the automatically selected <b>{best_name}</b> classifier achieved <b>{best_m['accuracy']*100:.2f}%</b> "
        f"test accuracy, <b>{best_m['f1']*100:.2f}%</b> F1 score, and <b>{cv['accuracy_mean']*100:.2f}% ± {cv['accuracy_std']*100:.2f}%</b> "
        "in leak-free 5-fold cross-validation. Beyond binary classification, integrating LIME explanations and an "
        "interpretable AI-text stylometry score transforms a black-box classifier into an educational media-literacy assistant "
        "wrapped in a responsive 3D glassmorphism Streamlit interface.",
        s["body"],
    ))

    story.append(Paragraph("7.2 Known Limitations", s["h2"]))
    for lim in [
        "<b>Style vs. Fact:</b> The model learns linguistic and topical patterns from historical articles; it cannot verify brand-new claims against live primary sources.",
        "<b>Domain Shift:</b> Performance can decrease on satire, social-media slang, non-English articles, or topics underrepresented in the training data.",
        "<b>AI-Text Heuristic Accuracy:</b> Stylometric heuristics give a transparent estimate only; short or heavily edited passages may produce false positives or false negatives.",
    ]:
        story.append(Paragraph(f"• {lim}", s["bullet"]))

    story.append(Paragraph("7.3 Future Scope", s["h2"]))
    for fut in [
        "Fine-tune a compact transformer (e.g., DistilBERT / DeBERTa) for richer semantic understanding alongside LIME/SHAP explanations.",
        "Integrate real-time retrieval-augmented fact-checking (RAG) against verified news APIs and fact-check databases.",
        "Expand the training corpus with multilingual news datasets and modern LLM-generated fake-news benchmarks.",
        "Add URL scraping so users can paste a live article link directly, plus browser-extension deployment.",
    ]:
        story.append(Paragraph(f"• {fut}", s["bullet"]))

    story.append(Spacer(1, 0.22 * inch))
    story.append(_callout(
        "<b>References &amp; Acknowledgments:</b> Fake and Real News Dataset (public NLP benchmark, "
        "<code>fake_or_real_news.csv</code>); Pedregosa et al., <i>Scikit-learn: Machine Learning in Python</i>; "
        "Ribeiro et al., <i>'Why Should I Trust You?': Explaining the Predictions of Any Classifier (LIME)</i>; "
        "Streamlit, Plotly, Matplotlib, Seaborn, Three.js, and ReportLab open-source libraries.",
        bg=LIGHT_BG, border=NAVY, style=s["callout"],
    ))

    doc.build(story, onFirstPage=_draw_header_footer, onLaterPages=_draw_header_footer)
    print(f"[generate_report] Saved {OUTPUT_PDF} ({OUTPUT_PDF.stat().st_size / 1024:.1f} KB)")
    return OUTPUT_PDF


if __name__ == "__main__":
    build_report()
