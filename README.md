# Airbnb Bordeaux: price prediction, clustering and recommendation

> 🚧 **Work in progress.** Phases 1 to 3 of CRISP-DM are done. The modeling part is coming next.

Project for the Advanced Machine Learning course at ESPRIM (4DS2, 2026-2027). It's a team assignment, but everything in this repo is my own work.
I use the public [Inside Airbnb](https://insideairbnb.com/) data for Bordeaux (listings from September 2026).

## The question

How do you estimate a fair price per night for an Airbnb in Bordeaux, find the main types of listings, and suggest similar listings to a traveler?

| Part | Business question | Problem type |
|---|---|---|
| A | What price per night? | Regression on `price` |
| A | Which price range (budget / standard / premium)? | Multi-class classification |
| A | Does the host look like a superhost? | Binary classification |
| B | What families of listings exist? | Clustering |
| C | Which listings are similar to this one? | Content-based recommendation |

## What's done so far

Everything is in [`notebooks/01_business_data_understanding_preparation.ipynb`](notebooks/01_business_data_understanding_preparation.ipynb).

**Data understanding.** 12,063 raw listings and 90 columns. About 36% have no price, and it turned out those are inactive listings, so they're out of scope.

**Data preparation.** Some numbers from the end of the notebook:

| Step | Result |
|---|---|
| Listings kept after cleaning | 7,613 (30 duplicates, 79 outliers removed) |
| New features | 23 (amenities, distance to the center, bathrooms, host seniority...) |
| Split | 70 / 15 / 15, **grouped by host** and done before any transformation, so no leakage |
| Columns after one-hot encoding | 95 |
| After feature selection (filter + RFECV + Lasso, majority vote) | 77 |
| PCA | 32 components keep 90% of the variance |

A few choices worth pointing out:
- the target is `log(price)`, chosen after comparing it with square root and Box-Cox
- outliers were checked with IQR, Z-score and a business rule, not just one method
- StandardScaler was compared with MinMax and MaxAbs before picking it
- the superhost class is imbalanced, so the train set is oversampled and class weights are used

## Next steps

- [ ] Part A: KNN, SVM, logistic regression, compared with cross-validation
- [ ] Part B: K-Means, hierarchical clustering, DBSCAN
- [ ] Part C: recommendation by similarity
- [ ] Evaluation and a small Streamlit app

## Run it

Open the notebook in Google Colab or Jupyter and run all cells. The data downloads by itself from Inside Airbnb.

```bash
pip install -r requirements.txt
```

## Stack

Python · pandas · scikit-learn · scipy · matplotlib · seaborn
