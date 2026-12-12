# Airbnb Bordeaux (machine learning)

Work in progress. Project for the Advanced Machine Learning course at ESPRIM (4DS2, fall 2026).

## The problem

Short-term rentals in Bordeaux have very different prices, even for listings that look similar. Two people would benefit from a model:

- a host who wants to set a price that matches the market (too high and the place stays empty, too low and they lose money)
- a traveler who wants to quickly find something that fits their criteria and budget

So the project has three parts:

1. Supervised learning: predict the price of a night (regression), the price range (budget, standard or premium) and whether a host has the profile of a superhost (classification)
2. Clustering: find the main families of listings
3. Recommendation: suggest listings that are close to one the traveler likes

I follow the CRISP-DM method. Phases 1 to 3 are done (business understanding, data understanding, data preparation). Modeling comes next.

## Data

Public data from [Inside Airbnb](https://insideairbnb.com/), snapshot of Bordeaux from 17 September 2026: 12,063 listings with 90 columns, plus the reviews and the list of neighbourhoods. The notebook downloads everything itself.

## Data preparation

About 36% of the listings had no price. I checked them and they were inactive, so I removed them instead of filling in the price. It's the target, so filling it would mean inventing the answer.

Then I split the data before doing any transformation: 70% for training, 15% for validation and 15% for testing. The split is done by host, because some hosts have dozens of almost identical apartments and I didn't want the same host in training and in test.

For the cleaning, I dropped empty columns, IDs and columns that give away the answer, plus 30 duplicates and 79 outliers. For the outliers I tried IQR, Z-score and a simple business rule and compared them.

I also created 23 new features, for example the distance to the city center, the number of amenities, the number of bathrooms (it was written as text) and how long the host has been on Airbnb.

Other choices:
- missing values: median for numbers, most frequent value for categories, both computed on the training set only
- target: log of the price, because a few very expensive listings make the distribution very skewed (I also tried square root and Box-Cox)
- one-hot encoding with rare categories grouped, then StandardScaler, since KNN, SVM, K-Means and PCA depend on distances
- feature selection with a filter, RFECV and Lasso: a column stays if at least 2 of the 3 methods keep it, which took me from 95 columns to 77
- superhosts are a minority, so oversampling and class weights for that model
- PCA with 32 components (90% of the variance), for the clustering part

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
