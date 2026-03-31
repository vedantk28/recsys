"""
src/model/two_tower.py  (v4 — fixed temperature, cleaner architecture)
────────────────────────────────────────────────────────────────────────
Key fix: temperature removed from the model.
It is now a fixed hyperparameter passed to the loss function, not a
learned parameter. The learned temperature was initialised at 0.07
(from SimCLR — wrong domain) and never escaped that region, causing
logits of 5-8 that saturate sigmoid and kill gradients.

Architecture is otherwise identical to v3.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class UserTower(nn.Module):
    def __init__(self, n_users, n_genders=2, n_ages=7, n_occs=21,
                 user_emb_dim=64, gender_emb_dim=8, age_emb_dim=8,
                 occ_emb_dim=16, hidden_dim=256, output_dim=64, dropout_p=0.1):
        super().__init__()
        self.user_emb   = nn.Embedding(n_users,   user_emb_dim)
        self.gender_emb = nn.Embedding(n_genders, gender_emb_dim)
        self.age_emb    = nn.Embedding(n_ages,    age_emb_dim)
        self.occ_emb    = nn.Embedding(n_occs,    occ_emb_dim)

        in_dim = user_emb_dim + gender_emb_dim + age_emb_dim + occ_emb_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, output_dim),
        )
        self._init()

    def _init(self):
        for emb in [self.user_emb, self.gender_emb, self.age_emb, self.occ_emb]:
            nn.init.normal_(emb.weight, 0, 0.01)
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, user_ids, gender_ids, age_ids, occ_ids):
        x = torch.cat([self.user_emb(user_ids), self.gender_emb(gender_ids),
                        self.age_emb(age_ids),   self.occ_emb(occ_ids)], dim=-1)
        return F.normalize(self.mlp(x), p=2, dim=-1)


class ItemTower(nn.Module):
    def __init__(self, n_items, n_genres=18, item_emb_dim=64, genre_dim=32,
                 hidden_dim=256, output_dim=64, dropout_p=0.1):
        super().__init__()
        self.item_emb      = nn.Embedding(n_items, item_emb_dim)
        self.genre_encoder = nn.Linear(n_genres, genre_dim, bias=False)

        in_dim = item_emb_dim + genre_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
            nn.ReLU(), nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, output_dim),
        )
        self._init()

    def _init(self):
        nn.init.normal_(self.item_emb.weight, 0, 0.01)
        nn.init.xavier_uniform_(self.genre_encoder.weight)
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, item_ids, genre_vecs):
        x = torch.cat([self.item_emb(item_ids),
                        self.genre_encoder(genre_vecs)], dim=-1)
        return F.normalize(self.mlp(x), p=2, dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, n_users, n_items, n_genres=18, n_genders=2,
                 n_ages=7, n_occs=21, hidden_dim=256, output_dim=64,
                 dropout_p=0.1):
        super().__init__()
        self.user_tower = UserTower(n_users, n_genders, n_ages, n_occs,
                                     hidden_dim=hidden_dim,
                                     output_dim=output_dim,
                                     dropout_p=dropout_p)
        self.item_tower = ItemTower(n_items, n_genres,
                                     hidden_dim=hidden_dim,
                                     output_dim=output_dim,
                                     dropout_p=dropout_p)
        # NO temperature parameter here — passed to loss instead

    def forward(self, user_ids, gender_ids, age_ids, occ_ids,
                item_ids, genre_vecs):
        u = self.user_tower(user_ids, gender_ids, age_ids, occ_ids)
        v = self.item_tower(item_ids, genre_vecs)
        # Raw cosine similarity — no temperature scaling here
        return (u * v).sum(dim=1)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)