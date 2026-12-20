# Airbnb Bordeaux: price prediction, clustering, recommendation and search

Machine learning project on the public [Inside Airbnb](https://insideairbnb.com/) data for Bordeaux (listings collected in September 2026), built step by step with the CRISP-DM method.

The project started as part of the Advanced Machine Learning course at ESPRIM (4DS2, 2026-2027), and I keep extending it on my own.

## The question

How do you estimate a fair price per night for an Airbnb in Bordeaux, find the main types of listings, and help a traveler find the right place?

| Part | Business question | Problem type |
|---|---|---|
| A | What price per night? | Regression |
| A | Which price range (budget, standard or premium)? | Multi-class classification |
| A | Does the host look like a superhost? | Binary classification |
| B | What families of listings exist? | Clustering |
| C | Which listings are similar to this one? | Content-based recommendation |
| D | Which listings match what I describe? | Semantic search on texts and photos |

## What's in the main notebook

1. Business understanding: goals and measurable success criteria.
2. Data understanding: 12,063 raw listings and 90 columns. About 36% have no price, and those turned out to be inactive listings.
3. Data preparation: 7,613 listings kept, 23 new features, a 70, 15, 15 split grouped by host and done before any transformation, one-hot encoding, scaling, feature selection and PCA.
4. Modeling.
   Part A compares linear and polynomial regression, KNN, SVM, a decision tree and XGBoost for the price, and KNN, SVM and logistic regression for the two classification tasks, with cross validation grouped by host.
   Part B compares K-Means, hierarchical clustering and DBSCAN.
   Part C recommends listings with cosine similarity on amenities, descriptions and listing characteristics.
   Every model and every grid search setting is saved in MLflow.
5. Evaluation: final models tested once on the test set, an error analysis, and SHAP to explain the price model.
6. Deployment: models saved with joblib and a small Gradio app that gives a price and shows what drives it, finds similar listings, and searches the listings with a sentence.

## Results on the test set

| Task | Final model | Result | Goal |
|---|---|---|---|
| Price | XGBoost | R² 0.71, MAE 35 € per night, median error 18% | R² of at least 0.60 |
| Price range | Logistic regression | Macro F1 0.73 | F1 of at least 0.65 |
| Superhost | SVM (RBF kernel, class weights) | AUC 0.90 | AUC of at least 0.75 |
| Clustering | K-Means with 3 groups | Silhouette 0.22 | Silhouette of at least 0.25 |
| Recommendation | Hybrid cosine similarity | Same room type in 99.8% of cases | Most recommendations similar |

Four goals out of five are reached. The clustering one isn't, because listings form a continuum rather than clearly separated groups. The three groups are still stable across methods: budget private rooms, standard apartments and large premium homes.

![Predicted vs actual price with XGBoost, and relative error by price range](images/price_predictions.png)

![Listing groups found by K-Means, hierarchical clustering and DBSCAN](images/clusters.png)

## What drives the price

I used SHAP to see how much each feature pushes the predicted price up or down. On average, capacity changes the price by 22%, the number of bedrooms by 17% and the distance to the city center by 13%. The price drops quickly in the first 3 to 4 km from the center and then barely changes. Room type and minimum stay come next, and listings that ask for long stays are cheaper per night.

The Gradio app shows the same kind of chart for every estimate, so a host can see why the model suggests that price.

![Average effect of each feature on the predicted price, measured with SHAP](images/shap_average_effect.png)

## What the guest reviews say

A second notebook, `reviews_nlp.ipynb`, reads the 517,000 guest reviews. A multilingual BERT model fine tuned on product reviews gives each one a score from 1 to 5 stars, a fastText model finds its language, and keywords in French and English find what it talks about (cleanliness, location, host, noise, bed, check-in, value, transport, equipment). The results are averaged per listing in `features/review_features.csv`.

The text score agrees well with the official Airbnb rating, which the model never saw (Spearman correlation 0.75). Reviews are 70% in French and 21% in English, and 74% are scored 5 stars. Value for money and check-in get the lowest scores when guests mention them.

Do the reviews help to predict the price? I trained the XGBoost model again with these features added. The cross validation R² goes from 0.78 to 0.79, but the validation R² goes from 0.77 to 0.76, so the gain is within the noise. The reviews mostly repeat what the location and the size already say, and a new listing has no reviews yet, so the final model stays without them. Both runs are saved in MLflow.

## Search by description and photo

A traveler rarely thinks in filters. They think "a house with a pool for the family" or "a quiet room for a student". The notebook `listing_search.ipynb` makes this kind of search possible.

Each listing gets two embeddings. The title and description go through `multilingual-e5-small`, a text model that works in French and English. The main photo goes through CLIP, which puts images and sentences in the same space, and a multilingual version of its text encoder reads the query. The two scores are put on the same scale and averaged. 7,630 listings are covered, 98% of them with their photo.

![Three searches and their first results](images/search_examples.jpg)

There is no ground truth for a search, so I used the amenity lists as labels: a search for a pool should bring up listings that have one. Six amenities were searched in French and in English, and I measured how many of the first 20 results have the amenity.

| Queries | Random | Keywords (TF-IDF) | Description | Photo | Both |
|---|---|---|---|---|---|
| With the amenity word ("piscine", "bathtub") | 26% | 57% | 50% | 49% | 58% |
| Plain sentences ("somewhere to swim in summer") | 26% | 33% | 36% | 46% | 48% |

When the query contains the amenity word, a keyword search is already good. When a traveler describes what they want to do, it falls to 33%, not far from random, while the combined search keeps most of its precision. The photo matters a lot for visible things like a pool or a garden, and the best mix gives equal weight to the photo and the description. English queries work better than French ones.

The Gradio app has a search tab: type a sentence, choose how much the photo counts, set a price limit and the number of guests, and see the photos of the best matches.

## Experiment tracking

Each model is logged in MLflow with its settings and validation scores, one experiment per task. The settings tried by each grid search are saved as nested runs, with their cross validation score and training time, so all the tries can be compared side by side instead of scrolling through the notebook. The final test results and the deployment bundle are stored in one last run.

The notebook reads the runs back to compare them, and on Colab it can open the MLflow interface in a new tab.

## Roadmap

This is a work in progress. Next steps:

- [x] Full CRISP-DM pipeline, from business understanding to a Gradio demo
- [x] Price explanations with SHAP, in the notebook and in the app
- [x] Experiment tracking with MLflow
- [x] Quick run mode that skips the slowest grid searches
- [x] Sentiment, language and topics of the 517,000 guest reviews, tested as price features
- [x] Semantic search on listing descriptions and photos, with a search tab in the app
- [ ] Impact of the 2026 French short-term rental rules (loi Le Meur) on the Bordeaux market
- [ ] FastAPI service, Docker image, tests and CI
- [ ] MCP server and an AI agent that uses the models as tools, with an evaluation set
- [ ] Permanent online demo

## Files

| File | Content |
|---|---|
| `airbnb_bordeaux.ipynb` | Main notebook: the CRISP-DM pipeline, MLflow tracking and the Gradio app |
| `reviews_nlp.ipynb` | Sentiment, language and topics of the guest reviews, run once on a GPU |
| `listing_search.ipynb` | Text and photo embeddings of the listings and evaluation of the search, run once on a GPU |
| `features/review_features.csv` | Review features per listing, made by `reviews_nlp.ipynb` |
| `features/listing_embeddings.npz` | Text and photo embeddings per listing, made by `listing_search.ipynb` |
| `images/` | Charts and examples shown in this README |
| `requirements.txt` | Python packages |

## Run it

Open `airbnb_bordeaux.ipynb` in Google Colab and run all cells. The data downloads by itself from Inside Airbnb.

By default `QUICK_RUN = True`: the four slowest models (SVR, XGBoost and the two SVM classifiers) reuse the best settings found by the full grid searches, and the notebook runs in about 5 minutes on a free Colab session. The final models and test results are the same. With `QUICK_RUN = False` every grid search runs again, which takes around 15 minutes.

To run it locally:

```bash
pip install -r requirements.txt
mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db
```

The second command opens the saved runs after the notebook has run.

The review features and the listing embeddings are already in the repository. To compute them again, run `reviews_nlp.ipynb` (about 12 minutes) and `listing_search.ipynb` (about 15 minutes, most of it to download the photos) in Colab with a GPU.

## Stack

Python, pandas, scikit-learn, XGBoost, SHAP, MLflow, Hugging Face Transformers, Sentence Transformers, CLIP, fastText, SciPy, matplotlib, seaborn, joblib and Gradio.
