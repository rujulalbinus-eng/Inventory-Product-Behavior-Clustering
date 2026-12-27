
# Inventory Product Behavior Clustering

## Project Overview
An Unsupervised Machine Learning project that groups products based on their sales and inventory behaviour.

## Problem Statement
Products have different demand patterns. This project identifies similar product behaviour to support better inventory planning.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Plotly

## Machine Learning Algorithms
1. K-Means Clustering
2. Agglomerative Clustering
3. DBSCAN

## Main Features
- Product behaviour analysis
- Data preprocessing
- Product clustering
- Cluster visualization
- Model comparison
- SKU search
- Inventory insights
- Downloadable reports

## Project Structure
- dataset: Input dataset
- notebooks: EDA notebook
- src: Machine learning code
- models: Saved model files
- reports: Generated reports
- app: Streamlit dashboard

## Installation

```bash
pip install -r requirements.txt
```

## Run Model Training

```bash
python src/train_model.py
```

## Run Dashboard

```bash
streamlit run app/dashboard.py
```

## Evaluation
Models are compared using Silhouette Score, cluster sizes, stability and interpretability.

## Responsible Use
The system provides indicative inventory observations for human review. It does not automatically generate purchase orders.
