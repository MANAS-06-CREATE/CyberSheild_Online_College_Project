# CyberShield — AI Email Spam Detection

A Streamlit web application for an academic spam/ham text-classification project.
It uses TF-IDF feature extraction and Logistic Regression.

## Files
- `app.py`: complete Streamlit UI and machine-learning pipeline
- `requirements.txt`: Python dependencies
- `.streamlit/config.toml`: dark cybersecurity theme
- `.gitignore`: excludes local environment and secrets

## Dataset
The app expects a CSV with two columns named exactly `Category` and `Message`.
`Category` values must include both `spam` and `ham`.

You can either:
1. Place `mail_data.csv` in the repository root before deploying; or
2. Upload it through the app's sidebar after it starts.

Do not commit private or personal email data to a public GitHub repository. Use an appropriately licensed, anonymized academic dataset.

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Create a GitHub repository named `cybershield-spam-detection`.
2. Upload `app.py`, `requirements.txt`, `.gitignore`, `.streamlit/config.toml`, and `mail_data.csv` (the supplied dataset is included in this project package).
3. Sign in at https://share.streamlit.io/ using GitHub.
4. Select **Create app**, choose your repository, branch `main`, and main file path `app.py`.
5. Optionally set a memorable app subdomain such as `cybershield-spam-demo`.
6. Deploy. Streamlit will provide a public `*.streamlit.app` URL.

The supplied `mail_data.csv` is included in the project root and will load automatically. You can still upload a replacement dataset using the sidebar. The app caches the model for the current runtime after training.

## Important project limitations
- This is a text-only classifier, not an email inbox integration.
- It does not inspect attachments, URLs, sender authentication, or headers.
- HAM means classified as non-spam by this model; it does not certify an email is safe.
- Confidence is a model probability, not a guarantee.
- Report test-set accuracy from the live app; do not invent or claim a result before running it.
