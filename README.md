# Audience Segmentation and Predictive Analytics

Synthetic audience research prototype using five simulated features and three latent groups. StandardScaler and PCA provide a two-dimensional visualization; K-Means and DBSCAN identify segments. K-Means is evaluated with silhouette and Davies–Bouldin scores. HistGradientBoostingClassifier predicts a simulated binary outcome using a stratified 75/25 train/test split, evaluated with ROC-AUC and F1.

## Run locally
Python 3.11 recommended.
```sh
pip install -r requirements.txt
python -m pytest -q
streamlit run app.py
```
Dashboard supports sample size, seed, clustering method, scatter plot, segment counts and CSV export. DBSCAN -1 indicates noise.

## Limitations
Synthetic features and labels are not real audience measurements. Clustering is exploratory and evaluated in-sample; classification uses held-out synthetic data. No external validation, production deployment or causal claims. PCA is for visualization; clustering uses all standardized features.
