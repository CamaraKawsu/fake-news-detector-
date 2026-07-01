# Fake News Detector (TF-IDF + Logistic Regression + LIME)

## Setup (run this before your presentation)

```bash
pip install -r requirements.txt
python build_model.py     # trains on real LIAR dataset, saves model.pkl (~15 sec)
streamlit run app.py      # opens the web app at localhost:8501
```

## What's actually happening, step by step

1. **Data** (`data/train.tsv`, `valid.tsv`, `test.tsv`): the real LIAR dataset
   (Wang, ACL 2017) — 10,269 / 1,284 / 1,283 political statements from
   PolitiFact, exactly matching the numbers in your presentation cheat sheet.
   Each row has one of 6 truth labels. `build_model.py` collapses these to
   binary: `true / mostly-true / half-true` → REAL, `barely-true / false /
   pants-fire` → FAKE.

2. **Class balancing** (`RandomOverSampler`): the training set has more REAL
   than FAKE examples, so we duplicate FAKE examples (only in the training
   set — never in validation/test) so the model doesn't just learn to guess
   REAL every time.

3. **Vectorization** (`TfidfVectorizer`): turns each sentence into a vector of
   numbers. Every word (and 2-word phrase) in the vocabulary gets a weight —
   high if it's frequent in this sentence but rare across all sentences
   (i.e. distinctive), near-zero for common words like "the" or "is".

4. **Classifier** (`LogisticRegression`): learns, from the TF-IDF vectors, a
   weight for every word that pushes the prediction toward FAKE or REAL.
   This is your "baseline model" — the one the script compares DistilBERT
   against.

5. **Explainability** (`LimeTextExplainer`): for one claim, LIME randomly
   deletes different words and re-runs the model hundreds of times (`num_samples=200`,
   matching your cheat sheet), watching how the FAKE/REAL probability moves
   each time. Words whose removal swings the prediction a lot get a high
   LIME weight — those are the words the app highlights and charts.

6. **App UI** (`app.py`): text box → Analyze button → verdict badge → Plotly
   gauge showing % credibility → LIME word highlighting + bar chart.

## Note on DistilBERT

This sandbox has no GPU and no access to Hugging Face's model hub, so it
can't fine-tune DistilBERT here. What's built and fully working is the
**TF-IDF + Logistic Regression baseline** exactly as described in Part 2 of
your script — same dataset, same LIME explainability, same UI. If your
partner already has the DistilBERT checkpoint from Colab, that model can be
swapped in by replacing `model.pkl` with one that exposes the same
`predict_proba(list_of_strings)` interface — everything else (LIME, gauge,
highlighting) works unchanged.
