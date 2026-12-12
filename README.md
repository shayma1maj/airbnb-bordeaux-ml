# Airbnb Bordeaux (machine learning)

Work in progress. Project for the Advanced Machine Learning course at ESPRIM (4DS2, fall 2026).

## The problem

Short-term rentals in Bordeaux have very different prices, even for listings that look similar. Two people would benefit from a model:

- a **host** who wants to set a price that matches the market (too high and the place stays empty, too low and they lose money)
- a **traveler** who wants to quickly find something that fits their criteria and budget

So the project has three parts:

1. **Supervised learning:** predict the price of a night (regression), the price range (budget, standard or premium) and whether a host has the profile of a superhost (classification)
2. **Clustering:** find the main families of listings
3. **Recommendation:** suggest listings that are close to one the traveler likes

I follow the CRISP-DM method. Phases 1 to 3 are done (business understanding, data understanding, data preparation). Modeling comes next.

## Data

Public data from [Inside Airbnb](https://insideairbnb.com/), snapshot of Bordeaux from 17 September 2026: 12,063 listings with 90 columns, plus the reviews and the list of neighbourhoods. The notebook downloads everything itself.

## Data preparation: what I did and why

**Only listings with a price.** About 36% of the listings had no price. When I looked at them, they were inactive listings. The price is what I want to predict, so filling it in would mean inventing the answer. I removed them.

**Split first, transform after.** I split the data into training (70%), validation (15%) and test (15%) before any imputation or scaling. Otherwise the test set would influence the transformations and the scores would be too optimistic. The split is also done **by host**: some hosts have dozens of almost identical apartments, and if they appeared in both training and test the model would be tested on things it has already seen.

**Cleaning.** I removed empty columns, IDs, and columns that give away the answer. I also removed 30 duplicates and 79 outliers. For the outliers I compared three methods (IQR, Z-score and a simple business rule) before choosing.

**23 new features.** For example the distance to the city center, the number of amenities, the number of bathrooms (which was written as text) and how long the host has been on Airbnb.

**Missing values.** Median for numbers (it isn't pulled by extreme values), most frequent value for categories. Both are learned on the training set only.

**Log of the price.** A few listings are very expensive, so the price distribution is very skewed. I compared the log with the square root and Box-Cox and kept the log.

**Encoding and scaling.** One-hot encoding for categories, because they have no natural order, with rare categories grouped together. Then StandardScaler, because KNN, SVM, K-Means and PCA all work with distances, and a feature with big values would dominate the others.

**Feature selection.** I used the three families of methods from the course: a filter, a wrapper (RFECV) and an embedded method (Lasso). A column is kept if at least two of the three keep it. That took the data from 95 columns to 77.

**Imbalanced classes.** Superhosts are a minority, so for that classification I oversample the training set and use class weights.

**PCA.** 32 components keep 90% of the variance. I will use them for clustering.

## Where it stands

| | |
|---|---|
| Raw listings | 12,063 |
| After cleaning | 7,613 |
| Training, validation, test | 5,303, 1,162 and 1,148 listings |
| Final columns | 77 |

## Next steps

- [ ] KNN, SVM and logistic regression, compared with cross validation (also grouped by host)
- [ ] K-Means, hierarchical clustering and DBSCAN
- [ ] Recommendation based on similarity between listings
- [ ] Evaluation, and maybe a small Streamlit app

## Run it

Open the notebook from the `notebooks` folder in Google Colab and run all cells. To run it locally, install the libraries with `pip install -r requirements.txt` and open it in Jupyter.
