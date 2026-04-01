# DLL AI Command Center

**AI Security Risk Governance Platform** — built for DLL's vendor finance context.

A production-grade Streamlit app demonstrating AI underwriting security governance across:

- OWASP LLM Top 10 (all 10 vectors with DLL-specific attack scenarios)
- MITRE ATLAS threat posture tracking
- NIST AI Risk Management Framework (MAP / GOVERN / MEASURE)
- EU AI Act — Article 13 (XAI / SHAP) & Article 14 (HITL)
- GDPR — data minimisation & immutable audit trail
- Human-in-the-Loop (HITL) underwriting decision workflow
- Executive risk dashboard with KPIs, funnel & compliance status

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Fork this repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select this repo → `app.py` → Deploy
