"""Frozen RGB readouts with shared state queries and isolated candidate values."""
import torch
from torch import nn

from consequence_readouts import ConsequenceReadout, DUAL, spatial_encoding

NAMES = ("vae_dual", "dino_dual", "dino_task_local", "dino_current_local", "dino_real_dual")


class EvidenceReadout(ConsequenceReadout):
    def __init__(self, name, tasks=6):
        super().__init__(DUAL, tasks=tasks, width=128)
        if name not in NAMES:
            raise ValueError(name)
        self.method = name
        self.local = name in ("dino_task_local", "dino_current_local")
        self.dino = name != "vae_dual"
        self.image_projection = nn.Linear(384 if self.dino else 16, 128)
        for block in self.blocks:
            hidden = 512 if self.local else 608
            block.feedforward = nn.Sequential(nn.Linear(128, hidden), nn.GELU(), nn.Linear(hidden, 128))
        self.register_buffer("position16", spatial_encoding(16, 128))
        if self.local:
            self.region_queries = nn.Parameter(torch.randn(1, 8, 128) * .02)
            self.current_attention = nn.MultiheadAttention(128, 4, batch_first=True, dropout=0)
            self.future_attention = nn.MultiheadAttention(128, 4, batch_first=True, dropout=0)
            self.current_norm = nn.LayerNorm(128)
            self.future_norm = nn.LayerNorm(128)

    def projected(self, image, role):
        tokens = self.image_projection(image)
        positions = torch.cat((torch.zeros(1, 128, device=image.device), self.position16), 0) if self.dino else self.position14
        return tokens + positions[None, None] + self.camera_embedding.weight[None, :, None] + self.role_embedding.weight[role]

    def shared_queries(self, current, task):
        """This interface deliberately accepts only state and task."""
        tokens = self.projected(current, 0)
        batch = len(current)
        query = self.region_queries[:, None].expand(batch, 2, -1, -1) + tokens[:, :, :1]
        if self.method == "dino_task_local":
            query = query + self.task_embedding(task)[:, None, None]
        query = query.flatten(0, 1)
        patches = tokens[:, :, 1:].flatten(0, 1)
        return self.current_norm(query + self.current_attention(query, patches, patches, need_weights=False)[0])

    def candidate_endpoint(self, current, task, future, queries=None):
        cur, fut = self.projected(current, 0), self.projected(future, 1)
        if self.local:
            patches = fut[:, :, 1:].flatten(0, 1)
            evidence = self.future_norm(queries + self.future_attention(queries, patches, patches, need_weights=False)[0])
            evidence = evidence.reshape(len(current), 2, 8, 128).flatten(1, 2)
            spatial = torch.cat((cur[:, :, 0], fut[:, :, 0], evidence), 1)
        else:
            spatial = torch.cat((cur.flatten(1, 2), fut.flatten(1, 2)), 1)
        tokens = torch.cat((self.value_query.expand(len(current), -1, -1),
                            self.task_embedding(task)[:, None], spatial), 1)
        for block in self.blocks[:3]:
            tokens = block(tokens)
        return self.value_output(tokens[:, 0]).squeeze(-1), tokens

    def independent_value(self, current, task, own_future):
        query = self.shared_queries(current, task) if self.local else None
        return self.candidate_endpoint(current, task, own_future, query)[0]

    def forward(self, current, task, first_future, second_future):
        query = self.shared_queries(current, task) if self.local else None
        v1, first = self.candidate_endpoint(current, task, first_future, query)
        v2, second = self.candidate_endpoint(current, task, second_future, query)
        preference = (self.ordered_preference(task, first, second, None, None)
                      - self.ordered_preference(task, second, first, None, None)) / 2
        return v1, v2, preference
