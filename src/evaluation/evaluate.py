import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.sparse import load_npz

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src" / "models"))   # two_tower, content_based

from two_tower import TwoTower
from content_based import user_profile
from metrics import recall_at_k, ndcg_at_k, average_precision_at_k


ALS_DIR = REPO_ROOT / "saved_models" / "als_baseline"
TT_DIR = REPO_ROOT / "saved_models" / "two_tower"
TT_LOGQ_DIR = REPO_ROOT / "saved_models" / "two_tower_logq"
CB_DIR = REPO_ROOT / "saved_models" / "content_based"
OUT_DIR = REPO_ROOT / "saved_models" / "evaluation"

SAMPLE_SIZE = 50_000
KS = [10, 20]
TOP_N = max(KS)
BATCH = 1000
SEED = 42


matrix_train = load_npz(ALS_DIR / "matrix_train.npz").tocsr()
df_test = pd.read_parquet(ALS_DIR / "df_test.parquet")
n_users, n_games = matrix_train.shape
print("users:", n_users, " games:", n_games)

rng = np.random.default_rng(SEED)
sample_users = rng.choice(n_users, size=SAMPLE_SIZE, replace=False)

# per user: the set of held-out games = the relevant set scored against.
test_by_user = (
    df_test.groupby("user_code")["app_code"].apply(lambda s: set(s.tolist())).to_dict()
)

# per user: training games + weights
train_games = {}
train_values = {}
for u in sample_users:
    start, end = matrix_train.indptr[u], matrix_train.indptr[u + 1]
    train_games[u] = matrix_train.indices[start:end]
    train_values[u] = matrix_train.data[start:end]


game_popularity = np.bincount(matrix_train.indices, minlength=n_games).astype(np.float32)

def score_popularity(batch):
    return np.tile(game_popularity, (len(batch), 1))


als = np.load(ALS_DIR / "model.npz", allow_pickle=True)
als_user_factors = als["user_factors"]
als_item_factors = als["item_factors"]

def score_als(batch):
    return als_user_factors[batch] @ als_item_factors.T


def make_two_tower_scorer(model_dir):
    config = json.load(open(model_dir / "config.json"))
    max_history = config["max_history"]
    item_vectors = np.load(model_dir / "item_vectors.npy")

    model = TwoTower(config["n_games"], dim=config["dim"])
    model.load_state_dict(torch.load(model_dir / "model.pt"))
    model.eval()

    def score(batch):
        pool_items = torch.zeros(len(batch), max_history, dtype=torch.long)
        pool_weights = torch.zeros(len(batch), max_history)
        for i, u in enumerate(batch):
            games, weights = train_games[u], train_values[u]
            order = np.argsort(weights)[::-1][:max_history]      # most-played first
            pool_items[i, : len(order)] = torch.from_numpy(games[order].astype(np.int64))
            pool_weights[i, : len(order)] = torch.from_numpy(weights[order].astype(np.float32))
        with torch.no_grad():
            query = model.encode_users(pool_items, pool_weights).numpy()
        return query @ item_vectors.T

    return score

score_two_tower = make_two_tower_scorer(TT_DIR)
score_two_tower_logq = make_two_tower_scorer(TT_LOGQ_DIR)


tag_vectors = np.load(CB_DIR / "tag_vectors.npy")

def score_content(batch):
    profiles = np.zeros((len(batch), tag_vectors.shape[1]), dtype=np.float32)
    for i, u in enumerate(batch):
        profiles[i] = user_profile(tag_vectors, train_games[u], train_values[u])
    return profiles @ tag_vectors.T


def evaluate(score_fn):
    scores_at = {}
    for k in KS:
        scores_at[k] = {"recall": [], "ndcg": [], "ap": []}

    for start in range(0, len(sample_users), BATCH):
        batch = sample_users[start : start + BATCH]
        scores = score_fn(batch)

        for i, u in enumerate(batch):
            scores[i, train_games[u]] = -np.inf   # mask games seen in training

        top_n = np.argpartition(scores, -TOP_N, axis=1)[:, -TOP_N:]

        for i in range(len(batch)):
            row = top_n[i]
            ranked = row[np.argsort(scores[i, row])[::-1]]
            relevant = test_by_user[batch[i]]
            for k in KS:
                scores_at[k]["recall"].append(recall_at_k(ranked, relevant, k))
                scores_at[k]["ndcg"].append(ndcg_at_k(ranked, relevant, k))
                scores_at[k]["ap"].append(average_precision_at_k(ranked, relevant, k))

    row = {}
    for k in KS:
        row[f"Recall@{k}"] = np.mean(scores_at[k]["recall"])
        row[f"NDCG@{k}"] = np.mean(scores_at[k]["ndcg"])
        row[f"MAP@{k}"] = np.mean(scores_at[k]["ap"])
    return row


models = {
    "Popularity": score_popularity,
    "Content (tags)": score_content,
    "ALS": score_als,
    "Two-Tower": score_two_tower,
    "Two-Tower (logQ)": score_two_tower_logq,
}

results = {}
for name, score_fn in models.items():
    print("evaluating", name, "...")
    results[name] = evaluate(score_fn)

table = pd.DataFrame(results).T
column_order = []
for k in KS:
    for m in ("Recall", "NDCG", "MAP"):
        column_order.append(f"{m}@{k}")
table = table[column_order].round(4)

print()
print(f"Ranking metrics on {SAMPLE_SIZE:,} held-out users (full-catalogue ranking):")
print(table.to_string())

OUT_DIR.mkdir(parents=True, exist_ok=True)
table.to_csv(OUT_DIR / "metrics.csv")
print("\nsaved table to", OUT_DIR / "metrics.csv")
