# Pet HealthIQ

A Streamlit prototype for organizing veterinary visit records, reviewing OCR-extracted information, and exploring historical patterns. It is a record-management and review aid, not a diagnostic or treatment system.

## Run locally (Windows CMD)

```cmd
py -m venv .venv
.venv\Scripts\activate
py -m pip install -r requirements.txt
streamlit run app.py
```

The `data` folder contains fictional demonstration records only. Do not commit real veterinary records, personal information, API keys, or other secrets to GitHub.

## Deploy

Push this folder to a private GitHub repository named `Pet-HealthIQ`, then deploy `app.py` using Streamlit Community Cloud. A private source repository does not automatically make the deployed app private; configure app access controls before uploading real records.

## Important

OCR output can be wrong. Review every extracted field against the original veterinary document. Do not treat pattern matches or synthetic demo results as clinical evidence.
