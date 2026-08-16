import json
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
ALS_DIR = REPO_ROOT / "saved_models" / "als_baseline"
META_PATH = REPO_ROOT / "data" / "raw" / "games_metadata.json"
OUT_DIR = REPO_ROOT / "saved_models" / "content_based"


def load_tags():
    tags_by_app = {}
    with open(META_PATH) as f:
        for line in f:
            record = json.loads(line)
            tags_by_app[record["app_id"]] = record["tags"]
    return tags_by_app


def build_tag_vectors(app_ids, tags_by_app):
    n_games = len(app_ids)

    tag_set = set()
    for a in app_ids:
        for tag in tags_by_app.get(int(a), []):
            tag_set.add(tag)
    vocab = sorted(tag_set)

    tag_to_col = {}
    for j, tag in enumerate(vocab):
        tag_to_col[tag] = j

    multi_hot = np.zeros((n_games, len(vocab)), dtype=np.float32)
    for i, a in enumerate(app_ids):
        for tag in tags_by_app.get(int(a), []):
            multi_hot[i, tag_to_col[tag]] = 1.0

    games_per_tag = multi_hot.sum(axis=0)
    idf = np.log(n_games / games_per_tag)
    tag_vectors = multi_hot * idf

    norms = np.linalg.norm(tag_vectors, axis=1, keepdims=True)
    tag_vectors = tag_vectors / np.clip(norms, 1e-8, None)

    return tag_vectors, vocab


def user_profile(tag_vectors, item_codes, weights):
    # Playtime-weighted average of the user's games' tag vectors, re-normalised
    weights = weights.reshape(-1, 1)
    profile = (tag_vectors[item_codes] * weights).sum(axis=0) / weights.sum()
    return profile / np.clip(np.linalg.norm(profile), 1e-8, None)


def content_scores(tag_vectors, profile):
    # Cosine of a unit profile against every game
    return tag_vectors @ profile


if __name__ == "__main__":
    app_ids = np.load(ALS_DIR / "app_ids.npy", allow_pickle=True)
    tags_by_app = load_tags()

    tag_vectors, vocab = build_tag_vectors(app_ids, tags_by_app)

    print("games:", len(app_ids), " tags in vocab:", len(vocab))

    has_vector = (np.linalg.norm(tag_vectors, axis=1) > 0).sum()
    print("games with a content vector:", has_vector,
          f"({100 * has_vector / len(app_ids):.1f}%)")
    print("games with NO tags:", len(app_ids) - has_vector)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "tag_vectors.npy", tag_vectors)
    with open(OUT_DIR / "tag_vocab.json", "w") as f:
        json.dump(vocab, f)
    print("saved tag_vectors", tag_vectors.shape, "to", OUT_DIR)
