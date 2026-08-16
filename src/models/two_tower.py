"""Two-tower retrieval model over a shared game-embedding table."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoTower(nn.Module):
    def __init__(self, n_games, dim=64):
        super().__init__()
        self.game_embedding = nn.Embedding(n_games, dim)
        self.user_mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)
        )
        self.item_mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim)
        )
        nn.init.normal_(self.game_embedding.weight, std=0.05)

    def encode_users(self, pool_items, pool_weights):
        # pool_items/pool_weights: (B, K), zero-padded; padded slots carry weight 0.
        emb = self.game_embedding(pool_items)                # (B, K, dim)
        weights = pool_weights.unsqueeze(-1)                 # (B, K, 1)
        weighted_sum = (emb * weights).sum(dim=1)            # (B, dim)
        total = pool_weights.sum(dim=1, keepdim=True)        # (B, 1)
        pooled = weighted_sum / total.clamp(min=1e-8)
        user_vec = self.user_mlp(pooled)
        return F.normalize(user_vec, dim=-1)

    def encode_items(self, item_codes):
        emb = self.game_embedding(item_codes)
        item_vec = self.item_mlp(emb)
        return F.normalize(item_vec, dim=-1)
