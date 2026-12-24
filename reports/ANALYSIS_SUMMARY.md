# Analysis summary

- Input files: 29
- TF-IDF matrix shape: 29 x 12000
- Best tested K: 2
- Best cosine silhouette: 0.1994

## Interpretation

The best score among K=2..8 is still low. The result is evidence of weak cluster separation under this baseline, not evidence that the corpus has a natural partition into 2 classes.

The cluster assignment and top terms are in the CSV files. Review those together with the source documents before assigning semantic names to clusters.
