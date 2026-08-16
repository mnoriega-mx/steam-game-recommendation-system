import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import load_npz

from two_tower import TwoTower


REPO_ROOT = Path(__file__).resolve().parents[2]
ALS_DIR = REPO_ROOT / "saved_models" / "als_baseline"

DIM = 64
MAX_HISTORY = 50
BATCH_SIZE = 1024   # doubles as the number of in-batch negatives per example
EPOCHS = 3
LEARNING_RATE = 1e-3
TEMPERATURE = 0.05
USE_LOGQ = True     # toggle the in-batch popularity correction
SEED = 42

OUT_DIR = REPO_ROOT / "saved_models" / ("two_tower_logq" if USE_LOGQ else "two_tower")


torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

device = "mps" if torch.backends.mps.is_available() else "cpu"
print("device:", device)


matrix_train = load_npz(ALS_DIR / "matrix_train.npz").tocsr()
n_users, n_games = matrix_train.shape
print("users:", n_users, " games:", n_games, " train interactions:", matrix_train.nnz)

indptr = matrix_train.indptr
item_codes = matrix_train.indices
values = matrix_train.data.astype(np.float32)

row_lengths = np.diff(indptr)
assert row_lengths.min() >= 2, "some user has too few training games for leave-one-out"

# logQ: subtract log P(game) from each candidate's logit to debias negatives.
if USE_LOGQ:
    game_counts = np.bincount(item_codes, minlength=n_games).astype(np.float64)
    item_prob = game_counts / game_counts.sum()
    log_item_prob = torch.tensor(
        np.log(np.maximum(item_prob, 1e-12)), dtype=torch.float32, device=device
    )


def build_batch(user_batch):
    batch_size = len(user_batch)
    target = np.zeros(batch_size, dtype=np.int64)
    pool_items = np.zeros((batch_size, MAX_HISTORY), dtype=np.int64)
    pool_weights = np.zeros((batch_size, MAX_HISTORY), dtype=np.float32)

    for b, u in enumerate(user_batch):
        start, end = indptr[u], indptr[u + 1]
        games = item_codes[start:end]
        weights = values[start:end]

        t = rng.integers(len(games))       # hold one game out as the target
        target[b] = games[t]

        pool_g = np.delete(games, t)
        pool_w = np.delete(weights, t)

        if len(pool_g) > MAX_HISTORY:      # keep the most-played games
            keep = np.argsort(pool_w)[-MAX_HISTORY:]
            pool_g = pool_g[keep]
            pool_w = pool_w[keep]

        pool_items[b, : len(pool_g)] = pool_g
        pool_weights[b, : len(pool_w)] = pool_w

    return (
        torch.from_numpy(target),
        torch.from_numpy(pool_items),
        torch.from_numpy(pool_weights),
    )


model = TwoTower(n_games, dim=DIM).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

all_users = np.arange(n_users)

for epoch in range(EPOCHS):
    rng.shuffle(all_users)
    running_loss = 0.0
    n_batches = 0

    for start in range(0, n_users, BATCH_SIZE):
        user_batch = all_users[start : start + BATCH_SIZE]
        target, pool_items, pool_weights = build_batch(user_batch)

        target = target.to(device)
        pool_items = pool_items.to(device)
        pool_weights = pool_weights.to(device)

        user_vec = model.encode_users(pool_items, pool_weights)
        item_vec = model.encode_items(target)

        logits = (user_vec @ item_vec.T) / TEMPERATURE

        if USE_LOGQ:
            logits = logits - log_item_prob[target].unsqueeze(0)

        labels = torch.arange(len(user_batch), device=device)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        n_batches += 1

    print(f"epoch {epoch + 1}/{EPOCHS}  mean loss {running_loss / n_batches:.4f}")


OUT_DIR.mkdir(parents=True, exist_ok=True)

model.eval()
with torch.no_grad():
    all_item_codes = torch.arange(n_games, device=device)
    item_vectors = model.encode_items(all_item_codes).cpu().numpy()

norms = np.linalg.norm(item_vectors, axis=1)
print("item vector norms  min/max:", norms.min().round(3), norms.max().round(3))

np.save(OUT_DIR / "item_vectors.npy", item_vectors)
torch.save(model.state_dict(), OUT_DIR / "model.pt")

config = {
    "dim": DIM,
    "max_history": MAX_HISTORY,
    "temperature": TEMPERATURE,
    "n_games": int(n_games),
    "n_users": int(n_users),
}
with open(OUT_DIR / "config.json", "w") as f:
    json.dump(config, f, indent=2)

print("saved item_vectors", item_vectors.shape, "and model.pt to", OUT_DIR)
