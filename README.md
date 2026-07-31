# Restaurant Recommendation System

This project is a restaurant and dish recommendation system for a food delivery platform in the Swiggy or Zomato style. The goal is to improve order frequency, retention, and discovery by showing each user restaurants they are more likely to order from, while still exposing them to new options when the system has little or no user history.

The repo implements a full pipeline:

1. Synthetic restaurant and interaction data generation plus EDA
2. Content-based recommendation using cuisine, location, cost, and rating features
3. Collaborative filtering with matrix factorization
4. Hybrid routing with cold-start fallback logic
5. Offline evaluation
6. FastAPI serving layer
7. Streamlit frontend

## Why Personalized Recommendations Matter

On a food delivery platform, recommendations are not just a convenience feature. They affect revenue and retention directly:

- Higher order frequency: users are more likely to order again when the first page already reflects their taste and local availability.
- Better retention: if the system repeatedly surfaces restaurants aligned with a user’s cuisine and price preferences, the product feels more relevant and habit-forming.
- Better discovery: the platform still needs to surface new restaurants and categories so the experience does not collapse into only the most popular items.
- Better cold-start handling: new users and new restaurants need a sane default path until interaction history accumulates.

This project is built around that product tradeoff: personalize when the system has signal, and fall back to robust popularity or content-based logic when it does not.

## Data And Simulation

The interaction data in this repo is synthetic. It is not real order-history data.

The simulation is intentionally biased to behave more like a real marketplace than a uniform random log:

- 2,000 restaurants are generated from a Bangalore-style restaurant catalog.
- 2,000 users are generated with power-law activity so a small number of users contribute many interactions and most users contribute few.
- 30,000 user-restaurant interactions are sampled.
- Each user is assigned 1 to 2 favorite cuisines.
- 70 percent of interactions are drawn from restaurants matching those preferred cuisines.
- The remaining interactions are drawn from restaurant popularity.
- Timestamps are generated so the data can be split with a time-based holdout.

Because the data is synthetic, the offline metrics are useful for comparing model behavior, but they are not evidence of production performance.

## EDA Highlights

Stage 1 generates the charts below from the synthetic dataset.

![Top cuisines](eda_plots/cuisine_dist.png)

![Cost distribution](eda_plots/cost_dist.png)

![User activity distribution](eda_plots/user_activity.png)

![Restaurant popularity distribution](eda_plots/restaurant_popularity.png)

The main patterns are consistent with the simulated design:

- Cuisine frequency is uneven, which creates a realistic long tail.
- Cost is concentrated around the mid-range, with a broad spread of affordable and premium options.
- User activity follows a long-tail pattern, which makes warm-user and cold-user handling meaningful.
- Restaurant popularity also has a long tail, which makes popularity fallback a reasonable baseline.

## Model Architecture

The system uses multiple recommendation strategies behind one hybrid interface.

```text
                   Synthetic restaurant data
                            |
                            v
                 EDA + feature preparation
                            |
          +-----------------+-----------------+
          |                                   |
          v                                   v
   Content model                        CF training data
   cuisine, location,                   time-based holdout
   cost, rating                                |
          |                                   v
          +-----------------+-----------------+
                            |
                            v
                    Hybrid recommender
             warm -> CF | cold -> content | new -> popularity
                            |
                            v
                       FastAPI service
              /health, /recommend, /similar/{id}
                            |
                            v
                      Streamlit frontend
            user lookup, history, recommendations, similar items
```

### Hybrid routing logic

- Warm users with at least 5 interactions use collaborative filtering.
- Users with some history but not enough for CF use content-based recommendations over their recent interactions.
- Completely new users use the popularity fallback.

## Evaluation Results

The table below uses the actual saved offline evaluation output in this repo.

| User Segment | Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---:|---:|---:|
| Warm (n=66) | Hybrid | 0.0000 | 0.0000 | 0.0000 |
| Warm (n=66) | Baseline | 0.0152 | 0.1515 | 0.0794 |
| Cold (n=232) | Hybrid | 0.0172 | 0.1724 | 0.0994 |
| Cold (n=232) | Baseline | 0.0254 | 0.2543 | 0.1452 |

Interpretation:

- The popularity baseline is strong for this synthetic data because popularity is baked into the simulation.
- The hybrid path does better on cold users than on warm users in this run, which suggests the CF branch is not yet producing strong top-10 ranking quality on the generated holdout.
- This is acceptable for the project stage because the emphasis is on the full system pipeline, cold-start behavior, and serving layer rather than on maximizing offline metrics on synthetic data.

## API

The FastAPI app exposes three endpoints:

- GET /health
- POST /recommend
- GET /similar/{restaurant_id}

### GET /health

Example response:

```json
{
  "status": "ok",
  "model_loaded": true
}
```

### POST /recommend

Request example:

```json
{
  "user_id": 120,
  "location": "BTM"
}
```

Response example:

```json
{
  "user_id": 120,
  "reason": "based on your order history (Collaborative Filtering)",
  "recommendations": [
    {
      "restaurant_id": 42,
      "name": "Restaurant_42",
      "cuisines": "North Indian, Chinese",
      "location": "BTM",
      "cost": 540.0,
      "rating": 4.1
    }
  ]
}
```

### GET /similar/{restaurant_id}

Example response:

```json
{
  "restaurant_id": 0,
  "recommendations": [
    {
      "restaurant_id": 18,
      "name": "Restaurant_18",
      "cuisines": "Italian, Cafe",
      "location": "Indiranagar",
      "cost": 680.0,
      "rating": 4.0
    }
  ]
}
```

### Quick cURL examples

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/recommend ^
  -H "Content-Type: application/json" ^
  -d "{\"user_id\":120,\"location\":\"BTM\"}"

curl http://localhost:8000/similar/0
```

## How To Run Locally

### 1. Create the data and model artifacts

Run the scripts in order if you need to regenerate everything from scratch:

```bash
python data_prep.py
python content_model.py
python cf_model.py
python evaluate.py
```

These scripts generate or refresh:

- restaurants.csv
- interactions.csv
- train_interactions.csv
- test_interactions.csv
- content_model.pkl
- cf_model.pkl
- eda_plots/
- evaluation_results.md

### 2. Start the FastAPI server

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

### 3. Start the Streamlit app

In a second terminal:

```bash
streamlit run app.py
```

The Streamlit UI expects the API to be running on http://localhost:8000.

### 4. Run the API smoke test

```bash
python test_api.py
```

## Project Files

- [data_prep.py](data_prep.py) generates the synthetic dataset and EDA plots.
- [content_model.py](content_model.py) builds the content-based similarity model.
- [cf_model.py](cf_model.py) trains the collaborative filtering model with a time-based split.
- [hybrid_model.py](hybrid_model.py) combines CF, content-based, and popularity logic.
- [evaluate.py](evaluate.py) computes Precision@10, Recall@10, and NDCG@10.
- [api.py](api.py) serves the recommendation endpoints.
- [app.py](app.py) provides the Streamlit frontend.

## Known Limitations

- The interaction log is synthetic, so the evaluation does not reflect real user behavior.
- There are no real-time signals such as clicks, dwell time, add-to-cart events, or session context.
- The offline evaluation is based on a single time-based holdout, not a full A/B testing framework.
- The current cold-start logic uses popularity and content similarity, but new-user personalization would need richer onboarding signals in production.
- The CF model is trained on simulated interactions and may not generalize to a real marketplace distribution.

## What Would Change In Production

With real product data, the system would need:

- Implicit feedback from clicks, impressions, dwell time, and add-to-cart events
- A streaming or near-real-time feature pipeline
- Candidate generation and ranking separated into different stages
- Experimentation infrastructure for A/B testing and guardrail metrics
- Freshness-aware logic for inventory, availability, location, and time-of-day context
- Better cold-start onboarding for new users and new restaurants

## Notes

The repo is structured so each stage can be run independently, but the serving path depends on the trained artifacts already being present in the project root.