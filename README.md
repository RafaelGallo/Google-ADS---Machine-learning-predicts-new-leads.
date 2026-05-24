# Google-ADS---Machine-learning-predicts-new-leads.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?logo=kaggle)
![Scikit-Learn](https://img.shields.io/badge/ScikitLearn-1.4-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-GPU-red?logo=xgboost)
![LightGBM](https://img.shields.io/badge/LightGBM-GPU-green)
![CatBoost](https://img.shields.io/badge/CatBoost-GPU-yellow)
![Optuna](https://img.shields.io/badge/Optuna-200trials-purple)

![](https://github.com/RafaelGallo/Google-ADS---Machine-learning-predicts-new-leads./blob/main/img/1.png?raw=true)

Supervised Regression + Unsupervised Clustering on Digital Marketing Data

## 💼 Business Problem

A digital marketing company manages multiple online advertising campaigns across
different channels, banners, placements, devices, audiences, and levels of user
engagement. Each campaign generates a large volume of data related to impressions,
clicks, conversions, costs, revenue, and customer interactions.

However, analyzing campaign performance manually can be challenging due to the
high number of variables involved and the dynamic behavior of users across
different marketing channels. Some campaigns may generate high traffic but low
conversion, while others may attract fewer users but produce better sales results
or higher return on investment.

The main business challenge is to understand which factors most influence sales
performance and to identify groups of campaigns or users with similar behavior.
This allows the company to optimize marketing investments, improve targeting
strategies, reduce wasted budget, and increase conversion rates.

This project combines supervised and unsupervised machine learning techniques.
A supervised regression model is used to predict sales or conversion-related
outcomes based on campaign characteristics and engagement metrics. In parallel,
unsupervised clustering is applied to segment campaigns or users into meaningful
groups according to their performance patterns.

By using these approaches together, the company can move from descriptive
analysis to predictive and strategic decision-making, supporting better budget
allocation, campaign optimization, audience segmentation, and performance
monitoring.

**Notebook 1 — Regression:**
> Predict campaign revenue before committing ad spend, enabling proactive
> budget allocation and optimization strategy.

**Notebook 2 — Clustering:**
> Segment campaigns into meaningful performance groups to identify
> high-value configurations and eliminate wasted spend.

## 📁 Dataset

| Field        | Value                                              |
|--------------|----------------------------------------------------|
| Source       | Kaggle — naniruddhan/online-advertising-digital-marketing-data |
| Rows         | 15,408                                             |
| Columns      | 12                                                 |

### Columns

| Column | Description |
|---|---|
| `month` | Month of the campaign |
| `day` | Day of the campaign |
| `campaign_number` | Campaign identifier (camp 1, camp 2, camp 3) |
| `user_engagement` | Engagement level (High, Medium, Low) |
| `banner` | Banner size (e.g. 728x90, 300x250) |
| `placement` | Ad placement identifier |
| `displays` | Number of ad impressions |
| `cost` | Total ad spend |
| `clicks` | Number of clicks received |
| `revenue` | Total revenue generated |
| `post_click_conversions` | Conversions after click |
| `post_click_sales_amount` | Sales amount after click |

## 🗂️ Project Structure

```
online-advertising-analysis/
│
├── notebooks/
│   ├── 01_regression.ipynb          # Supervised regression pipeline
│   └── 02_clustering.ipynb          # Unsupervised clustering pipeline
│
├── optimized_models/
│   ├── extra_trees.pkl
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── lightgbm.pkl
│   ├── catboost.pkl
│   └── hyperparameters.json
│
├── clustering_models/
│   ├── kmeans.pkl
│   ├── agglomerative.pkl
│   ├── dbscan.pkl
│   ├── robust_scaler.pkl
│   ├── clustering_model_info.json
│   └── predictions.csv
│
└── README.md
```

## 📓 Notebook 1 — Supervised Regression

### Pipeline

| Step | Description |
|---|---|
| 1 | Data Loading & Quick Overview |
| 2 | Lightweight Cleaning (dtypes, currency symbols) |
| 3 | Outlier Analysis (IQR method) |
| 4 | Outlier Treatment (Z-score Winsorization \\|z\\| > 3) |
| 5 | Null Value Treatment (median imputation) |
| 6 | Duplicate Check |
| 7 | Feature Engineering (Label Encoding) |
| 8 | Train/Test Split (80/20) |
| 9 | Baseline Model Comparison (13 models) |
| 10 | Hyperparameter Optimization (Optuna, 200 trials, GPU) |
| 11 | Final Model Evaluation (RMSE, MAE, R²) |
| 12 | Regression & Residuals Plots |
| 13 | Model Persistence (joblib) |

### Baseline Results

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Extra Trees | 0.9959 | 24.41 | 4.00 |
| Random Forest | 0.9958 | 24.75 | 4.40 |
| CatBoost | 0.9957 | 25.07 | 6.09 |
| LightGBM | 0.9954 | 25.99 | 5.95 |
| XGBoost | 0.9944 | 28.49 | 5.76 |

### Optimization

- Framework: **Optuna** (200 trials per model)
- Cross-validation: **5-fold CV** optimizing R²
- GPU acceleration: **XGBoost** (`device=cuda`), **LightGBM** (`device=gpu`), **CatBoost** (`task_type=GPU`)
- Progress tracking: **tqdm** with real-time best R² display

## 📓 Notebook 2 — Unsupervised Clustering

### Pipeline

| Step | Description |
|---|---|
| 1 | Data Loading & Preprocessing |
| 2 | Null Treatment (median imputation) |
| 3 | Feature Scaling (RobustScaler) |
| 4 | Optimal K — automatic (Elbow + Silhouette) |
| 5 | Optimal eps — automatic (KNN knee detection) |
| 6 | Optimal PCA n_components — automatic (95% variance) |
| 7 | Optimal t-SNE n_components — automatic (KL Divergence) |
| 8 | Model Training (KMeans, DBSCAN, Agglomerative) |
| 9 | Cluster Visualization (PCA 2D + t-SNE 2D) |
| 10 | Cluster Profiling (heatmap, radar chart, boxplots) |
| 11 | Business Conclusions & Recommendations |
| 12 | Model Persistence + Batch Inference |

### Clustering Metrics

| Model | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ |
|---|---|---|---|
| **KMeans** | **0.9533** | **0.4841** | **31795.74** |
| Agglomerative | 0.9514 | 0.5055 | 30840.91 |
| DBSCAN | N/A | N/A | N/A |

### Cluster Profiles

| Feature | High Performance | Low Performance |
|---|---|---|
| Campaigns | ~2.1% (328) | ~97.9% (15,080) |
| Displays | 232,414 | 10,794 |
| Clicks | 2,763 | 105 |
| Cost | 264 | 5 |
| Revenue | 459 | 8 |
| Post-Click Conversions | 1,258 | 15 |
| Post-Click Sales Amount | 61,319 | 835 |

## 📈 Results

### Regression
- Best model: **Extra Trees** (R²=0.9959, RMSE=24.41)
- Revenue is highly predictable from campaign performance features
- Clicks, displays, and post_click_conversions are the strongest predictors

### Clustering
- Best model: **KMeans** (Silhouette=0.9533)
- Two clearly separated segments identified
- High Performance campaigns generate **55x more revenue** with only **45x more spend**

## 💡 Business Recommendations

| ID | Recommendation |
|---|---|
| REG-1 | Use regression model as pre-flight check before committing ad spend |
| REG-2 | Pause campaigns with predicted revenue below defined threshold |
| CLU-1 | Scale budget 20-30% on High Performance cluster campaigns |
| CLU-2 | Audit and pause Low Performance campaigns with zero conversions |
| CLU-3 | Cross-reference clusters with banner size and placement features |
| CLU-4 | Track cluster membership over time for seasonal budget scheduling |

## 🛠️ Technologies

| Category | Tools |
|---|---|
| Language | Python 3.12 |
| Environment | Kaggle Notebook (GPU T4 x2) |
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn |
| ML — Regression | scikit-learn, xgboost, lightgbm, catboost |
| ML — Clustering | scikit-learn (KMeans, DBSCAN, Agglomerative) |
| Optimization | optuna |
| Dimensionality Reduction | PCA, t-SNE |
| Model Persistence | joblib |
| Progress | tqdm |

## ▶️ How to Run

### Kaggle Notebook

1. Fork the notebook on Kaggle
2. Add the dataset:
```
naniruddhan/online-advertising-digital-marketing-data
```
3. Enable GPU accelerator (T4 x2) in Settings
4. Run all cells in order:
   - `01_regression.ipynb`
   - `02_clustering.ipynb`

### Install dependencies locally

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm catboost optuna joblib tqdm scipy
```

## 💾 Saved Artifacts

```
optimized_models/
├── extra_trees.pkl          # Best regression model
├── random_forest.pkl
├── xgboost.pkl
├── lightgbm.pkl
├── catboost.pkl
└── hyperparameters.json     # Optuna best params + CV R² per model

clustering_models/
├── kmeans.pkl               # Best clustering model
├── agglomerative.pkl
├── dbscan.pkl
├── robust_scaler.pkl        # Scaler for inference
├── clustering_model_info.json
└── predictions.csv          # Full dataset with cluster labels
```

## 👤 Author

**Rafael**
Kaggle Profile: [kaggle.com](https://www.kaggle.com)
> Dataset: [Online Advertising Digital Marketing Data](https://www.kaggle.com/datasets/naniruddhan/online-advertising-digital-marketing-data)
