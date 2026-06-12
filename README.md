# Hybrid Fashion Recommendation System

Combines content-based filtering (TF-IDF on product descriptions) and collaborative filtering (SVD matrix factorisation) to recommend fashion products from a product catalogue.

## How It Works

- **Content-based:** TF-IDF vectorises product name/category/description; cosine similarity (`linear_kernel`) finds items with similar textual profiles
- **Collaborative filtering:** SVD (via `scikit-surprise`) factorises a user-item interaction matrix to surface items liked by similar users
- **Hybrid:** both similarity scores are combined to produce a final ranked recommendation list

## Setup

```bash
pip install -r requirements.txt
jupyter notebook hybrid_recommendation.ipynb
```

## Dataset

`fashion_products.csv` — synthetic fashion product catalogue with product name, category, sub-category, and simulated user ratings.
