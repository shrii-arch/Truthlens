import json
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).parent
MIN_WORDS = 50
BORDERLINE = 0.25  # heuristic margin, not a probability

st.set_page_config(page_title="TruthLens", page_icon="🔎")


@st.cache_resource
def load():
    model = joblib.load(ROOT / "model.joblib")  # only load files you trained yourself
    return model, json.loads((ROOT / "metrics.json").read_text())


def term_weights(pipeline, text):
    """Each term's push: positive is towards real-labelled."""
    vec, clf = pipeline.named_steps["tfidf"], pipeline.named_steps["clf"]
    x = vec.transform([text])
    coef = (clf.coef_[0] if hasattr(clf, "coef_")
            else clf.feature_log_prob_[1] - clf.feature_log_prob_[0])
    names = vec.get_feature_names_out()
    return sorted(((names[i], v * coef[i]) for i, v in zip(x.indices, x.data)),
                  key=lambda t: t[1])


st.title("TruthLens")
st.write("A second look at how a news article is written. "
         "It compares writing patterns and does **not** check facts.")

if not (ROOT / "model.joblib").exists():
    st.error("No model found. Run `python train.py`, then reload this page.")
    st.stop()
model, metrics = load()

text = st.text_area("Article text (English)", height=280,
                    placeholder="Paste the article body, not just the headline.")

if st.button("Analyse article", type="primary"):
    count = len(text.split())
    if count < MIN_WORDS:
        st.warning(f"Paste at least {MIN_WORDS} words. You have {count}.")
        st.stop()
    weights = term_weights(model, text)
    if not weights:
        st.warning("The model knows none of these words, so it can't assess this text.")
        st.stop()

    score = (model.decision_function([text])[0]
             if hasattr(model, "decision_function") else None)
    if score is not None and abs(score) < BORDERLINE:
        st.info("Borderline: the writing doesn't clearly match either group.")
    elif model.predict([text])[0] == 1:
        st.success("Resembles the real-labelled articles in the training data.")
    else:
        st.error("Resembles the fake-labelled articles in the training data.")

    left, right = st.columns(2)
    left.subheader("Leans real")
    left.markdown("\n".join(f"- {t}" for t, w in reversed(weights[-8:]) if w > 0) or "No terms")
    right.subheader("Leans fake")
    right.markdown("\n".join(f"- {t}" for t, w in weights[:8] if w < 0) or "No terms")
    st.caption("Check the claim against independent, trusted sources before sharing it.")

with st.expander("About this model"):
    st.write(f"{metrics['model']}, trained {metrics['trained_on']}.")
    f1 = metrics["test"]["macro avg"]["f1-score"]
    st.write(f"Macro-F1 on held-out articles from the same dataset: {f1:.3f}. "
             "Expect lower accuracy on news from other sources or years.")
