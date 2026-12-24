# Document Analysis & Classification

A reproducible baseline experiment for analyzing a collection of 29 English-language text files related to United Nations activities, mainly from 1993.

## Project contents

- `data/raw/` — the 29 source `.txt` files supplied for this experiment.
- `data/processed/tfidf_matrix.npz` — sparse TF-IDF document-term matrix.
- `data/processed/documents_index.csv` — explicit mapping between matrix row indices and source filenames.
- `data/processed/vocabulary.txt` — TF-IDF vocabulary.
- `reports/clustering_metrics.csv` — cosine silhouette scores for KMeans with K=2..8.
- `reports/document_clusters.csv` — cluster assignment for every source file using the best tested K.
- `reports/cluster_top_terms.csv` — highest-weighted terms per cluster.
- `reports/figures/silhouette_scores.png` — plot of clustering scores.
- `src/analyze.py` — script to reproduce the analysis.
- `tests/` — basic dataset integrity tests.

## Experimental setup

1. Read the 29 `.txt` files in numeric filename order.
2. Decode text using a sequence of common encodings.
3. Normalize whitespace and remove null characters.
4. Build TF-IDF features with:
   - English stop-word removal;
   - unigrams and bigrams (`ngram_range=(1, 2)`);
   - `min_df=2`, `max_df=0.95`;
   - maximum vocabulary size of 12,000;
   - sublinear term frequency.
5. Run KMeans for K=2 through K=8 (`random_state=42`, `n_init=20`).
6. Evaluate each clustering with the cosine silhouette score.

## Results

The TF-IDF matrix has **29 documents and 12000 features**.

Best result among the tested K values: **K=2**, cosine silhouette score **0.1994**.

| K | Cosine silhouette |
|---:|---:|
| 2 | 0.1994 |
| 3 | 0.1310 |
| 4 | 0.1488 |
| 5 | 0.1267 |
| 6 | 0.1415 |
| 7 | 0.1385 |
| 8 | 0.1485 |

The scores are low overall. This indicates that the documents do not form clearly separated clusters under this TF-IDF/KMeans baseline. The best score should not be interpreted as proof that the corpus naturally contains that exact number of topics.

## Run locally

Python 3.10+ is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/analyze.py
```

Run the basic tests:

```bash
pytest
```

## Important limitations

- The original class labels mentioned in an earlier script (`[7, 7, 8]`) are not included because the mapping from those labels to the 29 source files could not be verified.
- This repository performs **unsupervised clustering**, not supervised classification. It does not report accuracy, precision, recall, or F1 because no verified ground-truth labels are available.
- Some source text files may contain multiple sections or document fragments. Treating each file as one document can weaken topic separation.
- The cluster IDs are arbitrary numeric identifiers, not semantic class names.
- The analysis is a baseline. More advanced preprocessing (document segmentation, removal of recurring UN boilerplate, section-aware extraction, topic modeling, and embedding-based clustering) should be evaluated separately.

## Data provenance and redistribution

The text files were supplied by the project author and appear to contain United Nations documents/materials. Before making the repository public, verify the source URLs and the applicable UN terms for redistribution of the exact files. If redistribution is not permitted, remove `data/raw/` from the public repository and provide a download/preparation script or source links instead. Do not assume that public accessibility automatically means unrestricted redistribution.

## Reproducibility

The analysis uses a fixed random seed and saves the document-index mapping alongside the matrix. This avoids the earlier ambiguity caused by synthetic names such as `doc1.txt` and by relying on an implicit file order.
