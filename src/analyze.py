from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

def decode_file(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1", "utf-16", "mac_roman"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")

def main():
    paths = sorted(RAW_DIR.glob("*.txt"), key=lambda p: int(p.stem))
    if not paths:
        raise FileNotFoundError(f"No .txt files found in {RAW_DIR}")

    texts = []
    for path in paths:
        text = decode_file(path)
        text = re.sub(r"\s+", " ", text.replace("\x00", " ")).strip()
        texts.append(text)

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=12000,
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(texts)
    terms = np.asarray(vectorizer.get_feature_names_out())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    save_npz(PROCESSED_DIR / "tfidf_matrix.npz", X)
    (PROCESSED_DIR / "vocabulary.txt").write_text("\n".join(terms), encoding="utf-8")
    pd.DataFrame({"index": range(len(paths)), "filename": [p.name for p in paths]}).to_csv(
        PROCESSED_DIR / "documents_index.csv", index=False
    )

    metrics = []
    fitted = {}
    for k in range(2, min(9, len(paths))):
        model = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = model.fit_predict(X)
        score = silhouette_score(X, labels, metric="cosine")
        metrics.append({"n_clusters": k, "silhouette_cosine": score})
        fitted[k] = (model, labels)

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(REPORT_DIR / "clustering_metrics.csv", index=False)
    best_k = int(metrics_df.loc[metrics_df["silhouette_cosine"].idxmax(), "n_clusters"])
    model, labels = fitted[best_k]

    assignments = pd.DataFrame({
        "filename": [p.name for p in paths],
        "cluster": labels,
        "text_characters": [len(decode_file(p)) for p in paths],
    })
    assignments.to_csv(REPORT_DIR / "document_clusters.csv", index=False)

    rows = []
    for cluster_id in range(best_k):
        idx = np.where(labels == cluster_id)[0]
        mean_weights = np.asarray(X[idx].mean(axis=0)).ravel()
        for rank, term_idx in enumerate(np.argsort(mean_weights)[::-1][:20], 1):
            rows.append({
                "cluster": cluster_id,
                "rank": rank,
                "term": terms[term_idx],
                "mean_tfidf": float(mean_weights[term_idx]),
            })
    pd.DataFrame(rows).to_csv(REPORT_DIR / "cluster_top_terms.csv", index=False)

    print(f"Documents: {len(paths)}")
    print(f"TF-IDF matrix: {X.shape[0]} x {X.shape[1]}")
    print(f"Best K among tested values: {best_k}")
    print(metrics_df.to_string(index=False))

if __name__ == "__main__":
    main()
