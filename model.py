"""Pixel WAM with explicitly separated action proposal and specified-action RGB paths."""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    size: int = 224
    patch: int = 16
    width: int = 256
    heads: int = 4
    encoder_layers: int = 3
    decoder_layers: int = 3
    proprio_dim: int = 9
    language_dim: int = 1024
    horizon: int = 16
    action_dim: int = 7
    future_mode: str = "historical"


def backward_warp(current, displacement):
    """Independent cameras; target pixel samples source at center + (dx, dy)."""
    b, cameras, channels, h, w = current.shape
    y = (torch.arange(h, device=current.device, dtype=torch.float32) + .5) * (2 / h) - 1
    x = (torch.arange(w, device=current.device, dtype=torch.float32) + .5) * (2 / w) - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    base = torch.stack((xx, yy), -1)
    offset = displacement.float().permute(0, 1, 3, 4, 2) * displacement.new_tensor([2 / w, 2 / h]).float()
    grid = (base + offset).reshape(b * cameras, h, w, 2)
    return F.grid_sample(current.float().reshape(b * cameras, channels, h, w), grid,
                         mode="bilinear", padding_mode="border", align_corners=False
                         ).reshape(b, cameras, channels, h, w)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, context):
        b, n, d = x.shape
        h = self.heads
        q = self.q(x).reshape(b, n, h, d // h).transpose(1, 2)
        k, v = self.kv(context).reshape(b, -1, 2, h, d // h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.)
        return self.out(y.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    def __init__(self, width, heads, cross=False):
        super().__init__()
        self.norm1 = nn.RMSNorm(width)
        self.attn = Attention(width, heads)
        self.cross = Attention(width, heads) if cross else None
        self.norm2 = nn.RMSNorm(width)
        self.norm_cross = nn.RMSNorm(width) if cross else None
        self.up = nn.Linear(width, 2 * 3 * width)
        self.down = nn.Linear(3 * width, width)

    def forward(self, x, context=None):
        z = self.norm1(x)
        x = x + self.attn(z, z)
        if self.cross is not None:
            x = x + self.cross(self.norm_cross(x), context)
        a, b = self.up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(a) * b)


class Observation(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, p = cfg.width, cfg.patch
        n = (cfg.size // p) ** 2
        self.patchify = nn.Conv2d(3, d, p, stride=p)
        self.position = nn.Parameter(torch.randn(1, 2 * n, d) * .02)
        self.proprio = nn.Linear(cfg.proprio_dim, d)
        self.language = nn.Linear(cfg.language_dim, d)
        self.blocks = nn.ModuleList([Block(d, cfg.heads) for _ in range(cfg.encoder_layers)])
        self.norm = nn.RMSNorm(d)

    def image_tokens(self, images):
        b, cameras, c, h, w = images.shape
        x = self.patchify(images.reshape(b * cameras, c, h, w)).flatten(2).transpose(1, 2)
        return x.reshape(b, cameras * x.shape[1], -1) + self.position

    def forward(self, current, proprio, language):
        x = torch.cat([self.image_tokens(current), self.proprio(proprio)[:, None],
                       self.language(language)[:, None]], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class PixelWAM(nn.Module):
    def __init__(self, cfg=Config()):
        super().__init__()
        self.cfg = cfg
        self.observation = Observation(cfg)
        d, n = cfg.width, 2 * (cfg.size // cfg.patch) ** 2
        self.action_queries = nn.Parameter(torch.randn(1, cfg.horizon, d) * .02)
        self.action_decoder = nn.ModuleList([
            Block(d, cfg.heads, cross=True) for _ in range(cfg.decoder_layers)])
        self.action_out = nn.Linear(d, cfg.action_dim)
        self.action_in = nn.Linear(cfg.action_dim, d)
        self.action_positions = nn.Parameter(torch.randn(1, cfg.horizon, d) * .02)
        self.future_queries = nn.Parameter(torch.randn(1, n, d) * .02)
        self.future_decoder = nn.ModuleList([
            Block(d, cfg.heads, cross=True) for _ in range(cfg.decoder_layers)])
        self.rgb_out = nn.Linear(d, cfg.patch * cfg.patch * 3)
        # Small nonzero initialization permits immediate action-to-pixel gradients.
        nn.init.normal_(self.rgb_out.weight, std=.001)
        nn.init.zeros_(self.rgb_out.bias)
        if cfg.future_mode != "historical":
            assert cfg.future_mode in ("A0", "A1", "A1_raw", "A0_fast", "B1")
            nn.init.zeros_(self.rgb_out.weight)
        if cfg.future_mode == "B1":
            # New modules follow all shared initialization, preserving paired seeds.
            self.displacement_out = nn.Linear(d, cfg.patch * cfg.patch * 2)
            self.blend_out = nn.Linear(d, cfg.patch * cfg.patch)
            nn.init.zeros_(self.displacement_out.weight)
            nn.init.zeros_(self.displacement_out.bias)
            nn.init.zeros_(self.blend_out.weight)
            nn.init.constant_(self.blend_out.bias, -2.1972245773362196)

    def _unpatch(self, tokens, channels):
        b, p, s = tokens.shape[0], self.cfg.patch, self.cfg.size // self.cfg.patch
        pixels = tokens.reshape(b, 2, s, s, channels, p, p)
        return pixels.permute(0, 1, 4, 2, 5, 3, 6).reshape(b, 2, channels, s * p, s * p)

    def _action(self, context):
        x = self.action_queries.expand(context.shape[0], -1, -1)
        for block in self.action_decoder:
            x = block(x, context)
        return self.action_out(x)

    def _future(self, context, current, specified_action):
        if specified_action.shape[1:] != (self.cfg.horizon, self.cfg.action_dim):
            raise ValueError("Specified action must be B x 16 x 7, normalized with train statistics")
        action = self.action_in(specified_action) + self.action_positions
        memory = torch.cat([context, action], dim=1)
        x = self.future_queries.expand(context.shape[0], -1, -1)
        # Current image tokens retain patch location; generated residual is actual RGB.
        x = x + context[:, :x.shape[1]]
        for block in self.future_decoder:
            x = block(x, memory)
        delta = self._unpatch(self.rgb_out(x), 3)
        mode = self.cfg.future_mode
        if mode in ("historical", "A0"):
            return (current + .5 * torch.tanh(delta)).clamp(0, 1)
        if mode == "A0_fast":
            return (current + .5 * torch.tanh(2 * delta)).clamp(0, 1)
        if mode == "A1_raw":
            return (current + torch.tanh(delta)).clamp(0, 1)
        fill = (current + torch.tanh(.5 * delta)).clamp(0, 1)
        if mode == "A1":
            return fill
        displacement_logits = self._unpatch(self.displacement_out(x), 2)
        h, w = current.shape[-2:]
        displacement = displacement_logits.float().tanh() * current.new_tensor(
            [.25 * w, .25 * h]).view(1, 1, 2, 1, 1)
        alpha = self._unpatch(self.blend_out(x), 1).float().sigmoid()
        warped = backward_warp(current, displacement)
        # Detached scalars only; the RGB loss retains all branch gradients.
        self.future_diagnostics = {
            "displacement_saturation": (displacement_logits.detach().float().tanh().abs() > .95).float().mean(),
            "blend_mean": alpha.detach().mean(),
            "displacement_abs_pixels": displacement.detach().abs().mean(),
        }
        return (1 - alpha) * warped + alpha * fill

    def propose_action(self, current, proprio, language):
        return self._action(self.observation(current, proprio, language))

    def predict_future(self, current, proprio, language, specified_action):
        return self._future(self.observation(current, proprio, language), current, specified_action)

    def forward(self, current, proprio, language, specified_action):
        context = self.observation(current, proprio, language)
        # The proposal is computed before, and without reading, specified_action.
        return self._action(context), self._future(context, current, specified_action)


def generation_loss(pred_action, pred_rgb, actions, target_rgb, success):
    image = (pred_rgb - target_rgb).abs().mean()
    per_sample = (pred_action - actions).square().mean((1, 2))
    action = (per_sample * success).sum() / success.sum().clamp_min(1)
    return image + action, {"rgb_l1": image, "action_mse_success_only": action}


class Scorer(nn.Module):
    """Every future input is RGB, re-encoded here. V never reads the actions argument."""
    def __init__(self, group, cfg=Config(encoder_layers=2, decoder_layers=2), encode_future=False):
        super().__init__()
        if group not in ("D", "H", "V", "R"):
            raise ValueError(group)
        self.group, self.cfg = group, cfg
        self.encode_future = encode_future
        self.observation = Observation(cfg)
        self.action_in = nn.Linear(cfg.action_dim, cfg.width) if group in ("D", "H") else None
        self.action_positions = nn.Parameter(torch.randn(1, cfg.horizon, cfg.width) * .02) if self.action_in else None
        self.future_type = nn.Parameter(torch.randn(1, 1, cfg.width) * .02) if group != "D" else None
        self.query = nn.Parameter(torch.randn(1, 1, cfg.width) * .02)
        self.blocks = nn.ModuleList([Block(cfg.width, cfg.heads, cross=True) for _ in range(2)])
        self.head = nn.Linear(cfg.width, 1)

    def forward(self, current, proprio, language, actions=None, future=None):
        context = self.observation(current, proprio, language)
        if self.group in ("D", "H"):
            if actions is None:
                raise ValueError("D/H require specified actions")
            context = torch.cat([context, self.action_in(actions) + self.action_positions], dim=1)
        if self.group != "D":
            if future is None:
                raise ValueError("Visual route requires RGB input")
            if self.encode_future:
                tokens = self.observation(future, proprio, language)[:, :-2]
            else:
                tokens = self.observation.image_tokens(future)
            context = torch.cat([context, tokens + self.future_type], dim=1)
        x = self.query.expand(current.shape[0], -1, -1)
        for block in self.blocks:
            x = block(x, context)
        return self.head(x[:, 0]).squeeze(-1)
