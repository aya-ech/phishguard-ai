"""MEMBRE 4 - Interface. Depuis la racine : python -m streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from phishguard.email_model.predict_email import predict_email
from phishguard.email_model.preprocessing import extract_urls
from phishguard.fusion.explain import explain
from phishguard.fusion.fusion import fuse_scores
from phishguard.url_model.predict_url import predict_url

st.set_page_config(page_title="PhishGuard AI")
st.title("PhishGuard AI")
message = st.text_area("Message (facultatif)", height=200)
url = st.text_input("URL (facultatif)")

if st.button("Analyser"):
    if not message.strip() and not url.strip():
        st.error("Saisis un message ou une URL.")
        st.stop()
    urls = list(dict.fromkeys(([url.strip()] if url.strip() else []) + extract_urls(message)))
    try:
        email_result = predict_email(message) if message.strip() else None
        url_results = [predict_url(u) for u in urls]
        result = fuse_scores(email_result, url_results)
    except Exception as exc:
        st.error(f"Analyse impossible : {exc}")
        st.stop()

    if any(r.is_stub for r in [email_result, *url_results] if r):
        st.warning("Au moins un modele n'est pas encore branche : son score est factice.")
    st.metric("Risque global", f"{result.score:.0%}", result.level, delta_color="off")
    if email_result:
        st.write(f"**Message** : {email_result.score:.0%} ({email_result.label})")
    for u, r in zip(urls, url_results):
        st.write(f"**URL** : {r.score:.0%} ({r.label})")
        st.code(u)   # texte inerte, non cliquable
    st.subheader("Explications et conseils")
    st.write(explain(result))
