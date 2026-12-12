# airbnb-bordeaux-ml

Work in progress. Advanced Machine Learning course project, ESPRIM 4DS2 (2026-2027).

The idea: take the Inside Airbnb data for Bordeaux and
- predict the price of a night (regression), the price range and whether a host is a superhost (classification)
- group listings into types (clustering)
- recommend similar listings

Right now only the first 3 CRISP-DM phases are done (business understanding, data understanding, data preparation). It's all in `notebooks/01_business_data_understanding_preparation.ipynb`.

Some things from the prep part:
- started with 12,063 listings, about a third had no price (inactive), ended with 7,613 after cleaning
- 23 new features, like distance to the city center and number of amenities
- train/val/test split by host so the same host never ends up in two sets
- log of the price as target, tried sqrt and Box-Cox too
- feature selection with a filter, RFECV and Lasso, kept the columns at least 2 of them agreed on (95 -> 77)
- PCA: 32 components for 90% of the variance

Next: KNN / SVM / logistic regression, then K-Means, CAH, DBSCAN, then the recommendation part and maybe a Streamlit app.

To run it, open the notebook in Colab and run everything, the data downloads itself.
