# Steam Game Recommendation System

A recommender system for the [Game Recommendations on Steam](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam)
dataset (~25M implicit-feedback interactions over 29,698 games). It builds an ALS
matrix-factorization baseline and a two-tower neural retrieval model, adds a
content-based cold-start path from game tags, and evaluates them head-to-head with
ranking metrics on a shared temporal split.

## Approach

- **Implicit feedback.** There are no star ratings — only plays, hours, and reviews.
  The interaction signal is `value = log1p(hours) * (1.0 if is_recommended else 0.3)`.
- **ALS baseline.** Implicit matrix factorization (`implicit`, 64 factors) over a
  sparse user–item matrix.
- **Two-tower retrieval.** A user tower and an item tower map into a shared 64-dim
  space; the score is the cosine similarity of the two vectors. The user is encoded
  from the playtime-weighted average of the games they played — a function of
  *behaviour*, not a per-user id — so users unseen at training time can still be
  scored without retraining. Trained with an in-batch sampled-softmax loss plus a
  **logQ popularity correction**.
- **Content-based cold-start.** TF-IDF-weighted, L2-normalised tag vectors place a
  game by *what it is about*, giving a fallback for items and users with no useful
  interaction history.
- **Evaluation.** Recall@K, NDCG@K, and MAP@K, computed with a single protocol over
  a 50,000-user held-out sample so every model is comparable.

## Results

Full-catalogue ranking over 50,000 held-out users:

| Model              | Recall@10 | NDCG@10 | MAP@10 | Recall@20 | NDCG@20 | MAP@20 |
| ------------------ | --------: | ------: | -----: | --------: | ------: | -----: |
| Popularity         |    0.0375 |  0.0194 | 0.0120 |    0.0622 |  0.0261 | 0.0138 |
| Content (tags)     |    0.0118 |  0.0077 | 0.0055 |    0.0170 |  0.0092 | 0.0058 |
| ALS                |    0.0770 |  0.0443 | 0.0302 |    0.1168 |  0.0552 | 0.0330 |
| Two-Tower          |    0.0274 |  0.0157 | 0.0109 |    0.0435 |  0.0200 | 0.0120 |
| **Two-Tower (logQ)** | **0.0941** | **0.0528** | **0.0362** | **0.1463** | **0.0670** | **0.0399** |

The uncorrected two-tower is suppressed by in-batch popularity bias and loses to
ALS; the logQ correction fixes this and beats ALS on every metric.

## Project structure

```
data/
  raw/          # original Kaggle dataset (gitignored)
  processed/    # cleaned / transformed data (gitignored)
notebooks/      # exploration, preprocessing, and per-model prototypes
src/
  models/       # two-tower model + training, content-based cold-start
  evaluation/   # ranking metrics and the comparison script
saved_models/   # trained weights and vectors (gitignored)
```

## Setup

```bash
pip install -r requirements.txt
```

Download the [dataset](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam)
into `data/raw/` (`games.csv`, `users.csv`, `recommendations.csv`, `games_metadata.json`).

## Running

```bash
python src/models/train_two_tower.py     # train the two-tower model
python src/models/content_based.py        # build content-based tag vectors
python src/evaluation/evaluate.py         # score every model, print the table
```

## Stack

Python, PyTorch, NumPy/SciPy/pandas, and [`implicit`](https://github.com/benfred/implicit).
