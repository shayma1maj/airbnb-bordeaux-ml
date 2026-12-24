# Airbnb Bordeaux: prices, listing types, search and the 90 night rule

[![tests](https://github.com/shayma1maj/airbnb-bordeaux-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/shayma1maj/airbnb-bordeaux-ml/actions/workflows/tests.yml)

How much is a night in Bordeaux worth, and why? This project answers with 7,613 Airbnb listings, from the raw data to a page that anyone can use.

[![Price of the same flat in each district of Bordeaux, and what makes it go up or down](images/price_map.svg)](https://huggingface.co/spaces/shayma1maj/bordeaux-airbnb-prices)

**[Try the demo](https://huggingface.co/spaces/shayma1maj/bordeaux-airbnb-prices)**: the price of a home in each district, why, and a search with a sentence.

| Question | What I found |
|---|---|
| What is a listing worth? | Half of the predicted prices are less than 18% away from the real one (R² 0.71) |
| Did the 90 night rule of 2026 work? | A simple comparison gives a drop of 23% for the hosts it targets, but only 8% is left without the older trend |
| Who holds the market? | 1.8% of the hosts have 15% of the entire homes and 21% of the revenue |
| Can I just ask? | An AI agent answers from the models, with 38 right answers out of 42 on new questions |

An answer of the agent, from its final test:

> **I live in a one bedroom flat for 2 in Bordeaux Sud and want to rent it 115 nights. How much can I make with the limit?**
>
> With a price of 89 euros per night, you can rent your one-bedroom flat in Bordeaux Sud for 90 nights due to the yearly limit. This would generate an income of 8,010 euros, while renting for the full 115 nights without the limit would have earned you 10,235 euros.

The data comes from [Inside Airbnb](https://insideairbnb.com/) and was collected in September 2026. The project started as part of the Advanced Machine Learning course at ESPRIM (4DS2, 2026-2027), and I keep extending it on my own. I used an AI assistant for a good part of the code and of the texts, mostly for the later parts such as the web page, the API and the agent.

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
| E | Did the 90 night rule of 2026 change the market? | Causal analysis and time series |
| F | Can all this be used by asking a question? | AI agent with tools |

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
| Price range | Logistic regression | Macro F1 0.72 | F1 of at least 0.65 |
| Superhost | SVM (RBF kernel, class weights) | AUC 0.90 | AUC of at least 0.75 |
| Clustering | K-Means with 3 groups | Silhouette 0.22 | Silhouette of at least 0.25 |
| Recommendation | Hybrid cosine similarity | Same room type in 99.8% of cases | Most recommendations similar |

Four goals out of five are reached. The clustering one isn't, because listings form a continuum rather than clearly separated groups. The three groups are still solid, because hierarchical clustering finds the same ones for 9 listings out of 10: budget private rooms, standard apartments and large premium homes.

![Predicted vs actual price with XGBoost on the validation set, and relative error by price range](images/price_predictions.png)

![Listing groups found by K-Means, hierarchical clustering and DBSCAN](images/clusters.png)

## What drives the price

I used SHAP to see how much each feature pushes the predicted price up or down. On average, capacity changes the price by 23%, the number of bedrooms by 17.5% and the distance to the city center by 14%. The price drops quickly in the first 4 km from the center and then barely changes. Room type and minimum stay come next, and listings that ask for long stays are cheaper per night.

The Gradio app shows the same kind of chart for every estimate, so a host can see why the model suggests that price.

![Average effect of each feature on the predicted price, measured with SHAP](images/shap_average_effect.png)

## The market in SQL

The folder `sql/` answers three questions with SQL. DuckDB reads the file of Inside Airbnb directly, so there is no database to install. The cleaning rules are written again in SQL and find the same 7,613 listings as the Python code, which is a good check of both.

- A high price is not a high income. An entire home in Caudéran costs 155 € a night, the second highest price of the 24 areas compared, but it is only 23rd for the yearly revenue, with 12 nights rented. Floirac is 18th for the price and first for the revenue, with 66 nights.
- 1.8% of the hosts rent five entire homes or more. They have 15% of the homes and 21% of the revenue.
- Some well rated homes cost 40% less than the similar ones, or even less. The third query finds them.

These are medians for the areas, and the nights and the revenue are estimated by Inside Airbnb from the number of reviews.

## What the guest reviews say

A second notebook, `reviews_nlp.ipynb`, reads the 517,000 guest reviews. A multilingual BERT model fine tuned on product reviews gives each one a score from 1 to 5 stars, a fastText model finds its language, and keywords in French and English find what it talks about (cleanliness, location, host, noise, bed, check-in, value, transport, equipment). The results are averaged per listing in `features/review_features.csv`.

The text score agrees well with the official Airbnb rating, which the model never saw (Spearman correlation 0.75). Reviews are 70% in French and 21% in English, and 74% are scored 5 stars. Value for money and check-in get the lowest scores when guests mention them.

Do the reviews help to predict the price? I trained the XGBoost model again with these features added. The cross validation R² goes from 0.78 to 0.79 and the validation R² from 0.76 to 0.77, so the gain is small, about the size of the noise. The reviews mostly repeat what the location and the size already say, and a new listing has no reviews yet, so the final model stays without them. Both runs are saved in MLflow.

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

## Did the 90 night rule change the market?

Since 1 January 2026, a main home in the city of Bordeaux can be rented to tourists for 90 nights a year instead of 120. The [city council voted it](https://www.bordeaux.fr/le-mag/seance-du-8-juillet-2025-la-location-saisonniere-limitee-a-90-jours-pour-soutenir-le) after the national law of November 2024, the loi Le Meur. I found no other town in the data that changed its limit, so they show what could have happened without the rule. The notebook `rental_law.ipynb` compares both sides with 400,000 reviews from 2022 to August 2026.

| Entire homes in Bordeaux | Simple before and after | Older trend removed |
|---|---|---|
| All | -20% | -3.5%, not significant |
| Host with one home, where the rule can apply | -23% | -8.3% (interval from -11.7% to -4.8%) |
| Host with several homes, mostly outside the rule | -16% | +2.4%, not significant |

Bordeaux was already losing ground two years before the rule, so a simple comparison would give the rule far too much credit. What remains is a smaller drop for the hosts the rule targets. I tried to break this result with fake dates, other periods, other comparison towns and another model. The drop stays between 3% and 10%, and in the strictest version (3%) it cannot be told apart from zero.

![Effect of the rule for hosts with one home and with several homes, for seven versions of the test](images/rental_law_effect.png)

Homes above 90 nights are also less common: 15% of the single homes in Bordeaux from January to August 2026, against 20% a year before, while the share went from 19% to 21% in the other towns.

This fits with an effect of the rule but does not prove it. The drop starts in January, before hosts can reach the limit. Reviews only stand in for bookings, and the main home of a host is guessed from the number of homes they rent. The notebook only gives totals by group and by area and never says that a given listing breaks the rule.

![Change in Airbnb activity by district and town, 2026 compared with 2025](images/rental_law_map.png)

## A price for a new listing, and an API

The R² of 0.71 is for listings where everything is known, reviews and calendar included. A host who asks for a price before publishing has none of that, so I measured what the first version of the app really gives in this case, on the same 1,148 test listings.

| What the model knows | R² | Average error | Median error |
|---|---|---|---|
| Everything, reviews included | 0.71 | 35 € | 18% |
| First app: the form only, placed at the center of the town | 0.63 | 46 € | 26% |
| New model: the form only, placed at the center of the district or town | 0.66 | 39 € | 20% |

The first app is also 12% too high on a typical listing. Most of the problem was the position: every flat in Bordeaux is placed at the same central point. The new model asks for the district, and is trained only on what a host can fill in. It also follows one rule, one more bedroom or bathroom never lowers the price, which costs nothing in precision.

The model is served by a small FastAPI service in `api/`:

| Route | Answer |
|---|---|
| `POST /price` | Price per night, a range, and what pushes the price up or down |
| `POST /nights` | What the yearly limit on nights changes for a host |
| `GET /activity/{area}` | Reviews per month in a district or town |
| `GET /options` | Accepted areas, types of places and amenities |

The range is made to hold 80% of the real prices. It comes from the errors made on hosts that the model has never seen (conformal prediction), and each size of home has its own, because a private room or a large house is harder to guess than a small flat. It holds 78% of the prices of the test set. One test set can be lucky or not, so I did the same on 16 other splits by host: 79% on average, from 76.5% to 82.4%, and between 78% and 80% for each size of home.

The model is trained on September 2026 and guesses 6% too high on listings from March 2026, and 4% on June, so it has to be trained again with each new file.

Each change on GitHub runs the tests, builds the Docker image, starts it and asks it for a price.

## An assistant that uses the models

Everything above needs a notebook, a form or an API. The last part lets a host or a traveler simply ask: "My main home is a flat for 4 with 2 bedrooms in Chartrons. How much do I earn if I rent it 150 nights?"

`agent/server.py` is an MCP server, a standard way to give tools to an assistant. It has five tools built on the models of the project: the price of a home, the comparison of areas, the limit on nights, the activity of an area and the search in the listings. `agent/agent.py` is a small agent that uses them. It runs with an open language model, Qwen 3.5, through Ollama. There is no key and nothing to pay.

A language model can invent a number and sound sure, so four checks are done by code. A price given to a tool must come from the user or from another tool. A home is only a second home when the question says so. Every number of the answer must come from the question or from a tool, and the answer must be in the language of the question. If not, the model has to correct itself.

I wrote 146 questions in English and French. The first 104 were used to improve the agent, and the last 42 were asked once at the end, in `agent_evaluation.ipynb`.

| | Qwen 3.5, 9B | Qwen 3.5, 4B |
|---|---|---|
| Right answers | 38 of 42 (90%) | 34 of 42 (81%) |
| Right tool with the right arguments | 34 of 37 | 31 of 37 |
| Every number comes from a tool or from the question | 42 of 42 | 42 of 42 |
| Median time on a free Colab GPU | 6.4 s | 3.7 s |

With 42 questions, the real rate of the 9B model is somewhere between 78% and 96%. Asked alone, without the tools, both models are further from the market than the price model.

The two earlier tests gave 38 and 37 right answers with the 9B model, on other questions, so the total did not really move. What changed is the kind of mistake. In the second test, a host who wrote "I live in" was sometimes treated as the owner of a second home, and the agent said that the limit did not apply. In the final test the nine questions about the limit are right.

The most serious mistake left is about the future. Asked if prices will go up next summer, the agent says yes because the area has more guest reviews this year. The number is real, but the conclusion is not. The checks look at the numbers and not at the reasoning, so its answers still need a critical eye, and they do not replace the official rules.

## The online demo

The [demo](https://huggingface.co/spaces/shayma1maj/bordeaux-airbnb-prices) is a web page on Hugging Face, without a server. The price model is read from the same file as the API and computed in JavaScript, with the same explanation of each price. A test compares both on 300 random homes. This is fast enough to show on a map what the same home would cost in the 35 districts and towns.

The page also applies the 90 night rule and searches the photos with a sentence. The eight example searches use the description and the photo. A sentence typed by a visitor is only compared with the photos, because the second text model would double the download, which is already about 140 MB.

## Experiment tracking

Each model is logged in MLflow with its settings and validation scores, one experiment per task. The settings tried by each grid search are saved as nested runs, with their cross validation score and training time, so all the tries can be compared side by side instead of scrolling through the notebook. The final test results and the deployment bundle are stored in one last run.

The notebook reads the runs back to compare them, and on Colab it can open the MLflow interface in a new tab.

## Roadmap

Everything I planned for this project is done:

- [x] Full CRISP-DM pipeline, from business understanding to a Gradio demo
- [x] Price explanations with SHAP, in the notebook and in the app
- [x] Experiment tracking with MLflow
- [x] Quick run mode that skips the slowest grid searches
- [x] Sentiment, language and topics of the 517,000 guest reviews, tested as price features
- [x] Semantic search on listing descriptions and photos, with a search tab in the app
- [x] Impact of the 90 night rule of 2026 (loi Le Meur) on the Bordeaux market
- [x] FastAPI service, Docker image, tests and CI
- [x] Permanent online demo
- [x] MCP server and an AI agent that uses the models as tools, with an evaluation set
- [x] A price range for each size of home, and three questions about the market in SQL

## Files

| File | Content |
|---|---|
| `airbnb_bordeaux.ipynb` | Main notebook: the CRISP-DM pipeline, MLflow tracking and the Gradio app |
| `reviews_nlp.ipynb` | Sentiment, language and topics of the guest reviews, run once on a GPU |
| `listing_search.ipynb` | Text and photo embeddings of the listings and evaluation of the search, run once on a GPU |
| `rental_law.ipynb` | Effect of the 90 night rule: difference in differences, forecast, checks and map |
| `api/` | FastAPI service: price of a new listing, 90 night rule, activity by area |
| `train.py` | Trains the price model of the API and saves it in `models/` |
| `sql/` | Three questions about the market in SQL, run with DuckDB |
| `agent/` | MCP server, AI agent, the 146 questions and their scoring |
| `agent_evaluation.ipynb` | Results of the agent on the test questions, run once on a GPU |
| `demo/` | The online demo, a web page that computes the prices in the browser. `build_data.py` prepares its files and `build_picture.py` draws the picture at the top of this page |
| `tests/`, `.github/workflows/` | Tests, run on GitHub at each change |
| `Dockerfile` | Image of the API |
| `features/review_features.csv` | Review features per listing, made by `reviews_nlp.ipynb` |
| `features/listing_embeddings.npz` | Text and photo embeddings per listing, made by `listing_search.ipynb` |
| `features/monthly_activity.csv` | Reviews per month by district, town and type of host, made by `rental_law.ipynb` |
| `images/` | Charts and examples shown in this README |
| `requirements.txt` | Python packages of the notebooks |
| `requirements-api.txt`, `requirements-agent.txt`, `requirements-dev.txt` | Packages of the API, of the agent and of the tests |

## Run it

Open `airbnb_bordeaux.ipynb` in Google Colab and run all cells. The data downloads by itself from Inside Airbnb.

By default `QUICK_RUN = True`: the four slowest models (SVR, XGBoost and the two SVM classifiers) reuse the best settings found by the full grid searches, and the notebook runs in 5 to 9 minutes on a free Colab session. The final models and test results are the same. With `QUICK_RUN = False` every grid search runs again, which takes around 15 minutes.

To run it locally:

```bash
pip install -r requirements.txt
mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db
```

The second command opens the saved runs after the notebook has run.

The review features and the listing embeddings are already in the repository. To compute them again, run `reviews_nlp.ipynb` (about 12 minutes) and `listing_search.ipynb` (about 15 minutes, most of it to download the photos) in Colab with a GPU.

`rental_law.ipynb` runs in less than a minute without a GPU. Inside Airbnb only keeps about one year of data, so the December 2025 file it starts from will disappear at some point. The totals needed for the main result are saved in `features/monthly_activity.csv`.

To run the SQL queries, `pip install duckdb` and then `python -m sql.run`. The data downloads by itself.

To start the API and try it in the browser at http://localhost:8000/docs

```bash
pip install -r requirements-api.txt
uvicorn api.main:app
```

or with Docker:

```bash
docker build -t bordeaux-airbnb-api .
docker run -p 8000:8000 bordeaux-airbnb-api
```

To ask the agent a question, install [Ollama](https://ollama.com) and then:

```bash
pip install -r requirements-agent.txt
ollama pull qwen3.5:9b
python -m agent.agent "How much for a flat for 4 with 2 bedrooms in Chartrons?"
```

The model needs about 7 GB of memory, so a GPU helps. With `AGENT_MODEL=qwen3.5:4b` it needs half of that. The search in the listings also needs `sentence-transformers`.

`agent_evaluation.ipynb` runs in about 17 minutes in Colab with a free GPU.

To use the tools from another assistant that speaks MCP, add the server to its settings:

```json
{
  "mcpServers": {
    "bordeaux-airbnb": {
      "command": "python",
      "args": ["-m", "agent.server"],
      "env": {"PYTHONPATH": "/path/to/airbnb-bordeaux-ml"}
    }
  }
}
```

To train the model of the API again, install `requirements.txt` and run `python train.py`. The data downloads by itself. Then run `python -m demo.build_data` to update the demo.

To open the demo on your computer, run `python -m http.server -d demo` and go to http://localhost:8000

## Stack

Python, SQL, pandas, DuckDB, scikit-learn, XGBoost, SHAP, MLflow, Hugging Face Transformers, Sentence Transformers, CLIP, fastText, statsmodels, GeoPandas, SciPy, matplotlib, seaborn, joblib, Gradio, FastAPI, JavaScript, Transformers.js, MCP, Ollama, pytest, Docker and GitHub Actions.
