import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

st.set_page_config(page_title="CyberShield | AI Spam Detection", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: Inter, sans-serif;}
.stApp {background: radial-gradient(circle at 15% 0%, #142a4b 0, #091323 42%, #070d18 100%); color:#e7eef9;}
.block-container {padding-top: 1.5rem; max-width: 1200px;}
[data-testid="stSidebar"] {background:#0b1728; border-right:1px solid #1d3554;}
[data-testid="stMetric"] {background:#101f34; border:1px solid #23415f; padding:16px; border-radius:14px;}
[data-testid="stMetricLabel"] {color:#9db4cf;}
[data-testid="stMetricValue"] {color:#e9f4ff;}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:#102039; border-radius:9px 9px 0 0; color:#c5d7ed; padding:10px 16px;}
.stTabs [aria-selected="true"] {background:#173c5c !important; color:#65d7ff !important;}
.stButton>button, .stDownloadButton>button {background:linear-gradient(90deg,#087ca5,#1762a0); color:white; border:0; border-radius:10px; font-weight:700; min-height:44px;}
.stTextArea textarea {background:#0e1b2d; color:#eaf4ff; border:1px solid #2c4b6c; border-radius:12px;}
.hero {background:linear-gradient(110deg,rgba(15,40,68,.98),rgba(13,83,111,.92)); border:1px solid #2c6583; padding:25px 28px; border-radius:18px; margin-bottom:18px; box-shadow:0 12px 40px #0004;}
.hero h1 {color:#f1f8ff; font-size:2.15rem; margin:0;}
.hero p {color:#b7d5e9; margin:.45rem 0 0 0;}
.pill {display:inline-block; border:1px solid #2e829d; color:#7de1ff; border-radius:99px; padding:4px 10px; font-size:.75rem; letter-spacing:.08em; margin-bottom:10px;}
.panel {background:#101f34; border:1px solid #24415e; border-radius:15px; padding:18px;}
.result-spam {background:#391b2a; border:1px solid #a83b58; color:#ff9aaf; border-radius:14px; padding:20px; text-align:center; font-size:1.35rem; font-weight:800;}
.result-ham {background:#12352e; border:1px solid #2b8a6b; color:#83e3bc; border-radius:14px; padding:20px; text-align:center; font-size:1.35rem; font-weight:800;}
.muted {color:#9db4cf; font-size:.88rem;}
h1,h2,h3 {color:#edf6ff;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="pill">CYBERSECURITY • MACHINE LEARNING</div>
  <h1>🛡️ CyberShield</h1>
  <p>AI-powered email threat screening | TF-IDF + Logistic Regression</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training the spam detection model...")
def build_model(csv_bytes):
    df = pd.read_csv(BytesIO(csv_bytes))
    if not {"Category", "Message"}.issubset(df.columns):
        raise ValueError("Dataset needs columns named Category and Message.")
    df = df[["Category", "Message"]].dropna()
    df["Category"] = df["Category"].astype(str).str.strip().str.lower()
    df["Message"] = df["Message"].astype(str)
    df = df[df["Category"].isin(["spam", "ham"])]
    if len(df) < 10 or df["Category"].nunique() != 2:
        raise ValueError("Provide at least 10 labelled rows containing both spam and ham.")
    X = df["Message"]
    y = df["Category"].map({"spam": 0, "ham": 1}).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=3, stratify=y
    )
    vectorizer = TfidfVectorizer(min_df=1, stop_words="english", lowercase=True)
    xtr = vectorizer.fit_transform(X_train)
    xte = vectorizer.transform(X_test)
    model = LogisticRegression(max_iter=1000)
    model.fit(xtr, y_train)
    pred_train = model.predict(xtr)
    pred_test = model.predict(xte)
    return {
        "model": model, "vectorizer": vectorizer, "total": len(df),
        "train_n": len(X_train), "test_n": len(X_test),
        "train_acc": accuracy_score(y_train, pred_train),
        "test_acc": accuracy_score(y_test, pred_test),
        "cm": confusion_matrix(y_test, pred_test, labels=[0,1]),
        "spam_n": int((y == 0).sum()), "ham_n": int((y == 1).sum())
    }

with st.sidebar:
    st.markdown("## 🛰️ Control Center")
    st.markdown('<p class="muted">MODEL CONFIGURATION</p>', unsafe_allow_html=True)
    st.markdown("**Dataset source**")
    st.caption("If mail_data.csv is in the GitHub repository root, it loads automatically.")
    uploaded = st.file_uploader("Or upload labelled dataset CSV", type=["csv"])
    st.divider()
    st.markdown("**Detection engine**")
    st.code("TF-IDF\nLogistic Regression", language="text")
    st.markdown('<p class="muted">Labels: spam = 0 • ham = 1</p>', unsafe_allow_html=True)
    st.divider()
    st.caption("Academic prototype • Do not treat predictions as a guarantee of email safety.")

csv_bytes = None
if uploaded is not None:
    csv_bytes = uploaded.getvalue()
else:
    try:
        with open("mail_data.csv", "rb") as f:
            csv_bytes = f.read()
    except FileNotFoundError:
        st.warning("Dataset not found. Add mail_data.csv to the repository root or upload it in the sidebar.")
        st.markdown("""
        **Expected CSV structure**
        ```csv
        Category,Message
        ham,Hey are we meeting today?
        spam,You won a prize click here now
        ```
        """)
        st.stop()

try:
    result = build_model(csv_bytes)
except Exception as e:
    st.error(f"Dataset/model setup error: {e}")
    st.stop()

model, vectorizer = result["model"], result["vectorizer"]

st.markdown("### SYSTEM STATUS")
s1, s2, s3 = st.columns(3)
s1.metric("Model status", "ONLINE")
s2.metric("Training records", f'{result["train_n"]:,}')
s3.metric("Test accuracy", f'{result["test_acc"]*100:.2f}%')

tab1, tab2, tab3, tab4 = st.tabs(["🔎 Threat Scanner", "📁 Bulk Analysis", "📊 Security Analytics", "🧠 How It Works"])

with tab1:
    st.markdown("### Email Threat Scanner")
    st.markdown('<p class="muted">Paste the body of an email. The trained model will classify its text.</p>', unsafe_allow_html=True)
    email = st.text_area("EMAIL CONTENT", height=190, placeholder="Paste suspicious or legitimate email text here...")
    if st.button("⚡ SCAN EMAIL", use_container_width=True):
        if not email.strip():
            st.warning("Enter an email message before scanning.")
        else:
            vec = vectorizer.transform([email])
            pred = int(model.predict(vec)[0])
            probs = model.predict_proba(vec)[0]
            confidence = float(probs[pred]) * 100
            if pred == 0:
                st.markdown('<div class="result-spam">⚠ THREAT DETECTED — SPAM</div>', unsafe_allow_html=True)
                st.error("This message was classified as spam. Avoid clicking links or sharing sensitive information.")
            else:
                st.markdown('<div class="result-ham">✓ CLASSIFIED — HAM / LEGITIMATE</div>', unsafe_allow_html=True)
                st.success("The model classified this message as legitimate. Always verify unexpected requests independently.")
            a, b = st.columns(2)
            a.metric("Prediction confidence", f"{confidence:.2f}%")
            b.metric("Spam probability", f"{probs[0]*100:.2f}%")
            st.progress(confidence/100)
            st.caption("Probability is the model's estimate for its predicted class; it is not a calibrated security guarantee.")

with tab2:
    st.markdown("### Batch Email Screening")
    st.markdown('<p class="muted">Upload a CSV containing a Message column to scan multiple messages at once.</p>', unsafe_allow_html=True)
    batch = st.file_uploader("Upload email list CSV", type=["csv"], key="batch_csv")
    if batch:
        try:
            bdf = pd.read_csv(batch)
            if "Message" not in bdf.columns:
                st.error("The CSV must contain a Message column.")
            else:
                msgs = bdf["Message"].fillna("").astype(str)
                features = vectorizer.transform(msgs)
                preds = model.predict(features)
                conf = model.predict_proba(features).max(axis=1)*100
                out = bdf.copy()
                out["Detection"] = np.where(preds == 0, "SPAM", "HAM")
                out["Confidence (%)"] = np.round(conf, 2)
                st.dataframe(out, use_container_width=True, hide_index=True)
                st.download_button("⬇ Download scan report", out.to_csv(index=False).encode("utf-8"),
                                   "cybershield_scan_report.csv", "text/csv", use_container_width=True)
        except Exception as e:
            st.error(f"Could not process the file: {e}")

with tab3:
    st.markdown("### Model & Dataset Analytics")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total records", f'{result["total"]:,}')
    c2.metric("Spam samples", f'{result["spam_n"]:,}')
    c3.metric("Ham samples", f'{result["ham_n"]:,}')
    c4.metric("Training accuracy", f'{result["train_acc"]*100:.2f}%')
    left,right = st.columns(2)
    with left:
        st.markdown('<div class="panel">**Confusion Matrix**<p class="muted">Rows = actual labels • Columns = predicted labels</p></div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(result["cm"], index=["Actual Spam","Actual Ham"],
                                  columns=["Predicted Spam","Predicted Ham"]), use_container_width=True)
    with right:
        st.markdown('<div class="panel">**Dataset distribution**</div>', unsafe_allow_html=True)
        st.bar_chart(pd.DataFrame({"Messages":[result["spam_n"],result["ham_n"]]},
                                  index=["Spam","Ham"]))
    st.caption("Metrics are calculated using a stratified 80/20 train-test split. Accuracy depends on dataset quality and class balance.")

with tab4:
    st.markdown("### Detection Pipeline")
    steps = [
        ("01","Data collection","Load labelled email messages from mail_data.csv."),
        ("02","Preprocessing","Remove missing rows and normalize category labels."),
        ("03","TF-IDF vectorization","Convert email text into numerical feature vectors."),
        ("04","Model training","Train Logistic Regression using the training subset."),
        ("05","Classification","Predict spam (0) or ham (1) for unseen email text."),
        ("06","Evaluation","Measure accuracy on held-out test data.")
    ]
    for n,title,desc in steps:
        st.markdown(f'<div class="panel" style="margin-bottom:10px"><span style="color:#5bd7ff;font-weight:800">{n}</span> &nbsp; <b>{title}</b><br><span class="muted">{desc}</span></div>', unsafe_allow_html=True)
    st.info("Scope note: This prototype analyses text entered by the user. It does not connect to Gmail/Outlook, inspect attachments, verify URLs, or guarantee that a HAM message is safe.")

st.markdown("---")
st.markdown('<p class="muted" style="text-align:center">CYBERSHIELD • AI EMAIL SPAM DETECTION • COLLEGE PROJECT DEMONSTRATION</p>', unsafe_allow_html=True)
