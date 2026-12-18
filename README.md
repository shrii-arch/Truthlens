# TruthLens
Screens English news articles for writing patterns. It is not a fact checker.

## Run
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    # copy ISOT Fake.csv and True.csv into data/
    python train.py                  # or: python train.py external.csv
    streamlit run app.py

## Method
TF-IDF (1-2 word terms) feeds Linear SVM, Logistic Regression and Naive Bayes.
The winner is chosen by 5-fold cross-validated macro-F1 on the training split,
then scored once on the held-out split.

## Limitations
- ISOT's real articles come from one publisher (Reuters), mostly 2016-2017.
  Cleaning removes obvious tells, not all source and style bias.
- Only exact duplicates (after cleaning) are removed; near-duplicates can remain.
- A false article written in a sober style can pass, and the reverse.

## Before selling
- [ ] Confirm the dataset's terms allow commercial use of a model trained on it.
- [ ] Test on recent articles from sources not in the training data, and publish that score.
- [ ] Describe it as a screening or learning tool, never "detects the truth".
- [ ] Pin tested versions: pip freeze > requirements.lock
- [ ] Add your licence, support contact and refund terms.

## Sales listing (draft)
TruthLens: a complete Python and Streamlit project that shows how machine learning
screens news writing. Compares three models, shows which words drove each result,
and states its limits openly. Suited to students and teaching.

## Report paragraph
We use TF-IDF features and compare Linear SVM, Logistic Regression and Multinomial
Naive Bayes. The model is selected by cross-validated macro-F1 on training data and
evaluated once on held-out data. Because the dataset's classes come from different
sources, we also test externally and do not interpret predictions as fact verification.
