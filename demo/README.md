---
title: "What is a night in Bordeaux worth?"
emoji: 🗺️
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: true
license: mit
short_description: Airbnb prices in Bordeaux explained, and photo search
---

Describe a home and see its price per night in each district and town of Bordeaux, and what pushes it up or down. You can also search 7,613 listings with a sentence, in English or in French.

Everything runs in the browser, without a server:

* the price comes from the XGBoost model of my project, read from the same file as my API and computed in JavaScript. A test checks that both give the same prices and the same explanations.
* the search compares a sentence with the photos of the listings, with the multilingual version of CLIP.

The model was built with the public data of [Inside Airbnb](https://insideairbnb.com/) from September 2026. On listings it had never seen, it is wrong by 39 € per night on average.

The code, the notebooks and the tests are on [GitHub](https://github.com/shayma1maj/airbnb-bordeaux-ml).
