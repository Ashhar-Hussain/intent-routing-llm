"""CPU baselines: TF-IDF + logistic regression, and BGE-small embeddings + logistic regression.

Run: python -m src.baselines   (logs every run to MLflow in mlflow.db and writes results/baselines.json)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import mlflow
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

from src.common import SEED, add_typos, load_banking77, scores

ROOT = Path(__file__).resolve().parent.parent


def tfidf_model():
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ]
    )
    return make_pipeline(features, LogisticRegression(C=20, max_iter=3000, random_state=SEED))


def main() -> None:
    data = load_banking77()
    (xtr, ytr), (xva, yva), (xte, yte) = data["train"], data["val"], data["test"]
    xte_noisy = [add_typos(t) for t in xte]
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment("banking77-routing")
    results = {}

    # 1) TF-IDF word + character n-grams
    with mlflow.start_run(run_name="tfidf-logreg"):
        t0 = time.perf_counter()
        model = tfidf_model().fit(xtr, ytr)
        train_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = model.predict(xte)
        ms = (time.perf_counter() - t1) * 1000 / len(xte)
        r = {"val": scores(yva, model.predict(xva)), "test": scores(yte, pred),
             "test_typos": scores(yte, model.predict(xte_noisy)), "train_seconds": train_s, "ms_per_message": ms}
        mlflow.log_params({"model": "tfidf word1-2 + char2-5 + logreg", "C": 20})
        mlflow.log_metrics({"test_accuracy": r["test"]["accuracy"], "test_macro_f1": r["test"]["macro_f1"],
                            "typos_accuracy": r["test_typos"]["accuracy"], "ms_per_message": ms})
        results["tfidf_logreg"] = r

    # 2) BGE-small sentence embeddings (ONNX, CPU) + logistic regression
    from fastembed import TextEmbedding

    enc = TextEmbedding("BAAI/bge-small-en-v1.5")
    embed = lambda texts: np.array(list(enc.embed(texts)))  # noqa: E731
    with mlflow.start_run(run_name="bge-small-logreg"):
        t0 = time.perf_counter()
        etr = embed(xtr)
        clf = LogisticRegression(C=10, max_iter=3000, random_state=SEED).fit(etr, ytr)
        train_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = clf.predict(embed(xte))
        ms = (time.perf_counter() - t1) * 1000 / len(xte)
        r = {"val": scores(yva, clf.predict(embed(xva))), "test": scores(yte, pred),
             "test_typos": scores(yte, clf.predict(embed(xte_noisy))), "train_seconds": train_s, "ms_per_message": ms}
        mlflow.log_params({"model": "BAAI/bge-small-en-v1.5 + logreg", "C": 10})
        mlflow.log_metrics({"test_accuracy": r["test"]["accuracy"], "test_macro_f1": r["test"]["macro_f1"],
                            "typos_accuracy": r["test_typos"]["accuracy"], "ms_per_message": ms})
        results["bge_small_logreg"] = r

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "baselines.json").write_text(json.dumps(results, indent=2))
    for name, r in results.items():
        print(f"{name:18s} test acc {r['test']['accuracy']:.4f} F1 {r['test']['macro_f1']:.4f} | "
              f"typos acc {r['test_typos']['accuracy']:.4f} | {r['ms_per_message']:.2f} ms/msg | "
              f"train {r['train_seconds']:.0f}s")


if __name__ == "__main__":
    main()
