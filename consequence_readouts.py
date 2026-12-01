"""Matched-budget spatial readouts with isolated values and antisymmetric preferences."""
import math

import torch
from torch import nn
import torch.nn.functional as F

SINGLE = "current_single_future_transformer"
DUAL = "current_dual_future_transformer"
MATCHED = "current_matched_dual_future_difference"
ACTION = "current_dual_action_transformer"
SAME_LOCATION = "current_same_location_dual_future_difference"
NO_DIFFERENCE = "current_matched_dual_future_relation_concatenation"
MAIN_NAMES = (SINGLE, DUAL, MATCHED)


def grid(size, device=None):
    y, x = torch.meshgrid(torch.linspace(-1, 1, size, device=device),
                          torch.linspace(-1, 1, size, device=device), indexing="ij")
    return torch.stack((x, y), -1).reshape(-1, 2)


def spatial_encoding(size, width):
    xy = grid(size)
    frequency = 10000 ** (-torch.arange(width // 4).float() / (width // 4))
    angles = xy[:, :, None] * frequency[None, None, :] * math.pi
    return torch.cat((angles[:, 0].sin(), angles[:, 0].cos(),
                      angles[:, 1].sin(), angles[:, 1].cos()), -1)


class SpatialBlock(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attention_out = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                         nn.Linear(4 * width, width))

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(batch, length, 3, 4, width // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0)
        x = x + self.attention_out(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.feedforward(self.norm2(x))


class ConsequenceReadout(nn.Module):
    def __init__(self, name, tasks=6, width=128):
        super().__init__()
        if name not in (*MAIN_NAMES, ACTION, SAME_LOCATION, NO_DIFFERENCE):
            raise ValueError(name)
        self.name, self.width = name, width
        # Common modules are constructed before all method-specific modules.
        self.image_projection = nn.Linear(16, width)
        self.task_embedding = nn.Embedding(tasks, width)
        self.camera_embedding = nn.Embedding(2, width)
        self.role_embedding = nn.Embedding(2, width)
        self.value_query = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.value_query, std=0.02)
        self.blocks = nn.ModuleList([SpatialBlock(width) for _ in range(6)])
        self.value_output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.register_buffer("position14", spatial_encoding(14, width))
        self.register_buffer("position7", spatial_encoding(7, width))
        self.register_buffer("xy", grid(14))
        self.register_buffer("relative_distance", torch.cdist(grid(14), grid(14)).square())
        self.is_relation = name in (MATCHED, SAME_LOCATION, NO_DIFFERENCE)
        if name != SINGLE:
            self.preference_query = nn.Parameter(torch.empty(1, 1, width))
            nn.init.normal_(self.preference_query, std=0.02)
            self.candidate_embedding = nn.Embedding(2, width)
            self.preference_output = nn.Sequential(nn.LayerNorm(width, elementwise_affine=False),
                                                   nn.Linear(width, 1, bias=False))
        if name == ACTION:
            self.action_projection = nn.Linear(7, width)
            self.action_position = nn.Parameter(torch.empty(1, 16, width))
            nn.init.normal_(self.action_position, std=0.02)
        if self.is_relation:
            self.relation_projection = nn.Linear(32 if name == SAME_LOCATION else 36, width)
            if name != SAME_LOCATION:
                self.unmatched_projection = nn.Linear(1, width, bias=False)
                self.match_query = nn.Linear(16, 64, bias=False)
                self.match_key = nn.Linear(16, 64, bias=False)
                self.null_key = nn.Parameter(torch.zeros(64))
                self.position_strength = nn.Parameter(torch.tensor(0.0))
            if name != NO_DIFFERENCE:
                self.difference_role = nn.Parameter(torch.zeros(1, 1, width))

    def image_tokens(self, image, role=0):
        x = self.image_projection(image)
        x = x + self.position14[None, None] + self.camera_embedding.weight[None, :, None]
        return (x + self.role_embedding.weight[role]).flatten(1, 2)

    def relation(self, current, future):
        batch, cameras, count, _ = current.shape
        if self.name == SAME_LOCATION:
            matched = future
            offset = torch.zeros(batch, cameras, count, 2, device=current.device, dtype=current.dtype)
            confidence = torch.ones(batch, cameras, count, 1, device=current.device, dtype=current.dtype)
            null = torch.zeros_like(confidence)
            unmatched = torch.zeros_like(confidence)
        else:
            q, k = self.match_query(current), self.match_key(future)
            score = torch.einsum("bcnd,bcmd->bcnm", q, k) / 8
            score = score - F.softplus(self.position_strength) * self.relative_distance
            null_score = torch.einsum("bcnd,d->bcn", q, self.null_key).unsqueeze(-1) / 8
            weights = torch.softmax(torch.cat((score, null_score), -1).float(), -1)
            real, null = weights[..., :-1], weights[..., -1:]
            mass = real.sum(-1, keepdim=True).clamp_min(1e-6)
            matched = torch.einsum("bcnm,bcmd->bcnd", real, future.float()) / mass
            position_sum = torch.einsum("bcnm,md->bcnd", real, self.xy)
            offset = (position_sum - real.sum(-1, keepdim=True) * self.xy) / mass
            confidence = real.max(-1, keepdim=True).values
            unmatched = (1 - real.sum(-2).clamp(max=1)).unsqueeze(-1)
        relation = torch.cat((current, matched, matched - current, offset, confidence, null), -1)
        tokens = self.project_relation(relation)
        tokens = tokens + self.position14[None, None] + self.camera_embedding.weight[None, :, None]
        tokens = tokens + self.role_embedding.weight[0]
        pooled = F.avg_pool2d(future.permute(0, 1, 3, 2).reshape(batch * cameras, 16, 14, 14), 2)
        mass = F.avg_pool2d(unmatched.permute(0, 1, 3, 2).reshape(batch * cameras, 1, 14, 14), 2)
        pooled = pooled.flatten(2).transpose(1, 2).reshape(batch, cameras, 49, 16)
        mass = mass.flatten(2).transpose(1, 2).reshape(batch, cameras, 49, 1)
        outlet = self.image_projection(pooled)
        if self.name != SAME_LOCATION:
            outlet = outlet + self.unmatched_projection(mass)
        outlet = outlet + self.position7[None, None] + self.camera_embedding.weight[None, :, None]
        outlet = outlet + self.role_embedding.weight[1]
        return torch.cat((tokens.flatten(1, 2), outlet.flatten(1, 2)), 1), relation

    def project_relation(self, relation):
        remaining = relation[..., 16:48] if self.name == SAME_LOCATION else relation[..., 16:]
        return self.image_projection(relation[..., :16]) + self.relation_projection(remaining)

    def endpoint(self, current, task, own_future):
        relation = None
        if self.is_relation:
            spatial, relation = self.relation(current, own_future)
        elif self.name == ACTION:
            actions = self.action_projection(own_future) + self.action_position + self.role_embedding.weight[1]
            spatial = torch.cat((self.image_tokens(current, 0), actions), 1)
        else:
            spatial = torch.cat((self.image_tokens(current, 0), self.image_tokens(own_future, 1)), 1)
        query = self.value_query.expand(len(current), -1, -1)
        task_token = self.task_embedding(task)[:, None]
        x = torch.cat((query, task_token, spatial), 1)
        for block in self.blocks[:6 if self.name == SINGLE else 3]:
            x = block(x)
        value = self.value_output(x[:, 0]).squeeze(-1)
        return value, x, relation

    def independent_value(self, current, task, own_future):
        return self.endpoint(current, task, own_future)[0]

    def ordered_preference(self, task, first, second, relation1, relation2):
        left = first + self.candidate_embedding.weight[0]
        right = second + self.candidate_embedding.weight[1]
        query = self.preference_query.expand(len(first), -1, -1) + self.task_embedding(task)[:, None]
        parts = [query, left, right]
        if self.is_relation and self.name != NO_DIFFERENCE:
            delta = self.project_relation(relation1 - relation2)
            delta = delta + self.position14[None, None] + self.camera_embedding.weight[None, :, None]
            parts.append(delta.flatten(1, 2) + self.difference_role)
        x = torch.cat(parts, 1)
        for block in self.blocks[3:]:
            x = block(x)
        return self.preference_output(x[:, 0]).squeeze(-1)

    def forward(self, current, task, first_future, second_future):
        v1, first, relation1 = self.endpoint(current, task, first_future)
        v2, second, relation2 = self.endpoint(current, task, second_future)
        if self.name == SINGLE:
            preference = v1 - v2
        else:
            preference = (self.ordered_preference(task, first, second, relation1, relation2)
                          - self.ordered_preference(task, second, first, relation2, relation1)) / 2
        return v1, v2, preference

    def joint_preference(self, current, task, first_future, second_future):
        return self(current, task, first_future, second_future)[2]


def supervision(outputs, first_success, second_success):
    v1, v2, preference = outputs
    value_loss = (F.binary_cross_entropy_with_logits(v1.float(), first_success)
                  + F.binary_cross_entropy_with_logits(v2.float(), second_success)) / 2
    mixed = first_success != second_success
    rank_loss = (F.binary_cross_entropy_with_logits(preference[mixed].float(), first_success[mixed])
                 if mixed.any() else preference.sum() * 0)
    return value_loss + rank_loss, {"value_loss": value_loss.detach(), "rank_loss": rank_loss.detach(),
                                   "mixed_pairs": int(mixed.sum())}
