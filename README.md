# Dimensionality Reduction on Handwritten Digits

A practical, quantitative comparison of **PCA**, **SVD** and **t-SNE** on the scikit-learn Digits dataset (1,797 images, 8×8 pixels, 64 features, 10 classes).

The notebook explains each method, runs it from first principles and with scikit-learn, and then compares them on visualisation quality, compression, downstream classification, speed and the ability to embed new data.

![PCA vs SVD vs t-SNE in 2D](images/comparison.png)

## Key results

2D embeddings, none of which use the labels while fitting:

| | PCA | SVD (raw pixels) | t-SNE |
|---|---|---|---|
| Trustworthiness (1 = perfect) | 0.830 | 0.704 | **0.993** |
| 5-NN accuracy from 2 coordinates | 63.2% | 40.5% | **98.9%** |
| Silhouette score | 0.105 | -0.046 | **0.555** |
| Runtime (1,797 images) | **1.2 ms** | 3.0 ms | 5.5 s |
| Embeds new data | Yes | Yes | No |

- 21 PCA components keep 90% of the variance and 29 keep 95%. A 5-NN classifier on **20 components** matches the accuracy of all 64 pixels (98.7%).
- PCA is SVD of the *centred* data (verified numerically). SVD of the raw matrix spends its first component on the mean image, which makes it the weakest 2D view.
- t-SNE gives the best 2D picture and is robust to perplexity (15–50) and seed, but it is about 4,700× slower than PCA, has no `transform()` for new data, and its inter-cluster distances are not meaningful.
- Running PCA(30) before t-SNE gave no benefit at only 64 features.

## What is inside the notebook

1. Setup and data understanding
2. **PCA**: covariance and eigendecomposition, scree plot, component images, 2D/3D projections, reconstruction
3. **SVD**: worked example, Eckart–Young, SVD vs PCA, `TruncatedSVD`, reconstruction error
4. **t-SNE**: theory, perplexity sweep, seed stability, PCA before t-SNE
5. **Head-to-head comparison**: trustworthiness, kNN accuracy, silhouette, timing and scaling, accuracy vs number of components, out-of-sample behaviour
6. Reasoning, conclusions, a "which method for which task" guide, limitations and next steps

## Getting started

```bash
git clone https://github.com/<your-username>/dimensionality-reduction-digits.git
cd dimensionality-reduction-digits
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook dimensionality_reduction.ipynb
```

The dataset ships with scikit-learn, so nothing needs to be downloaded. A full run takes about two minutes on a single CPU core.

## Notes

- Embedding-quality scores (trustworthiness, kNN accuracy, silhouette) are computed on the data the embeddings were fitted on, so they describe structure rather than generalisation. The PCA/SVD classification pipelines are properly cross-validated.
- Timings come from one machine and one core. The ratios and scaling shape matter more than absolute values.
- The interactive 3D plots load Plotly from a CDN, so they need an internet connection.

## Tech stack

Python · NumPy · pandas · scikit-learn · Matplotlib · Seaborn · Plotly
