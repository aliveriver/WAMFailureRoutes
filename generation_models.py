"""Two equal-parameter residual adapters inside the actual future denoiser."""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def positions(height, width, channels, device):
    y, x = torch.meshgrid(torch.arange(height, device=device),
                          torch.arange(width, device=device), indexing="ij")
    frequency = torch.exp(torch.arange(channels // 4, device=device).float()
                          * (-math.log(10000) / (channels // 4)))
    return torch.cat([(v.flatten()[:, None] * frequency).sin() for v in (y, x)] +
                     [(v.flatten()[:, None] * frequency).cos() for v in (y, x)], -1)


class RelationBlock(nn.Module):
    def __init__(self, width=256, heads=4, hidden=1024):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0, batch_first=True)
        self.ff_norm = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, query, context):
        q, c = self.query_norm(query), self.context_norm(context)
        result = query + self.attention(q, c, c, need_weights=False)[0]
        return result + self.feedforward(self.ff_norm(result))


class FutureAdapter(nn.Module):
    def __init__(self, dit_width, latent_patch_channels, structure, width=256):
        super().__init__()
        self.structure = structure
        self.candidate_projection = nn.Linear(dit_width, width)
        self.latent_projection = nn.Linear(latent_patch_channels, width)
        self.camera = nn.Embedding(2, width)
        self.role = nn.Embedding(3, width)
        self.action_projection = nn.Linear(7, width)
        self.action_time = nn.Parameter(torch.randn(1, 16, width) * .02)
        self.action_role = nn.Embedding(3, width)
        self.scene = RelationBlock(width)
        self.response = RelationBlock(width)
        self.output = nn.Linear(width, dit_width, bias=False)
        nn.init.zeros_(self.output.weight)

    def projected_latent(self, latent, height, width, role):
        # Unfold the real VAE grid to exactly the DiT spatial patch grid.
        batch, cameras, channels, lh, lw = latent.shape
        ph, pw = lh // height, lw // width
        if lh % height or lw % width:
            raise RuntimeError("DiT patch grid does not divide VAE grid")
        patches = latent.reshape(batch, cameras, channels, height, ph, width, pw)
        patches = patches.permute(0, 1, 3, 5, 2, 4, 6).reshape(batch, cameras, height * width, -1)
        p = self.latent_projection(patches)
        pos = positions(height, width, p.shape[-1], p.device)
        return p + pos[None, None] + self.camera.weight[None, :, None] + self.role.weight[role]

    def action_tokens(self, action, reference):
        actions = torch.stack((action, reference, action - reference), 1)
        return (self.action_projection(actions) + self.action_time[:, None]
                + self.action_role.weight[None, :, None]).flatten(1, 2)

    def components(self, candidate, current, reference_future, action, reference_action):
        batch, cameras, height, width, _ = candidate.shape
        cur = self.projected_latent(current, height, width, 0).flatten(1, 2)
        ref = self.projected_latent(reference_future, height, width, 1)
        query = ref.flatten(1, 2)
        # Scene has no candidate-dependent feature or action input.
        scene = self.scene(query, torch.cat((cur, query), 1))
        candidate_tokens = (self.candidate_projection(candidate.flatten(2, 3))
                            + positions(height, width, query.shape[-1], query.device)[None, None]
                            + self.camera.weight[None, :, None] + self.role.weight[2]).flatten(1, 2)
        visual = torch.cat((cur, query, candidate_tokens), 1)
        response = self.response(scene, torch.cat((visual, self.action_tokens(action, reference_action)), 1))
        if self.structure == "difference":
            anchor = self.response(scene, torch.cat((visual, self.action_tokens(reference_action, reference_action)), 1))
            response = response - anchor
        return scene, response

    def forward(self, candidate, current, reference_future, action, reference_action):
        scene, response = self.components(candidate, current, reference_future, action, reference_action)
        return self.output(scene + response).reshape_as(candidate)


class GenerationAdapters(nn.Module):
    """Hooks run after each of the last two official DiT blocks."""
    def __init__(self, model, structure, dit_width, latent_patch_channels):
        super().__init__()
        self.layers = nn.ModuleList([FutureAdapter(dit_width, latent_patch_channels, structure) for _ in range(2)])
        self.context = None
        self.enabled = False
        self.allow_write = False
        self.handles = []
        self.grid = None
        blocks = model.net.blocks
        self.handles.append(model.net.register_forward_pre_hook(self.check_mode, with_kwargs=True))
        self.positions = [len(blocks) - 2, len(blocks) - 1]
        for offset, index in enumerate(self.positions):
            self.handles.append(blocks[index].register_forward_hook(self.make_hook(offset)))
        # Only the final frozen block follows a trainable adapter.
        # Checkpoint this block without changing upstream files.
        # Keep this frozen block outside the adapter's registered parameters.
        object.__setattr__(self, "last_block", blocks[-1])
        self.original_last_forward = self.last_block.forward
        def final_forward(*args, **kwargs):
            if torch.is_grad_enabled() and args[0].requires_grad:
                return checkpoint(self.original_last_forward, *args, use_reentrant=False, **kwargs)
            return self.original_last_forward(*args, **kwargs)
        self.last_block.forward = final_forward

    def check_mode(self, module, args, kwargs):
        mask = kwargs.get("condition_video_input_mask_B_C_T_H_W")
        # The official action path has an unconditioned action slot. Disable
        # writes automatically even if the caller left the adapter enabled.
        self.allow_write = (self.enabled and mask is not None
                            and bool((mask[:, :, 4] == 1).all())
                            and bool((mask[:, :, [6, 7]] == 0).all()))

    def make_hook(self, offset):
        def hook(module, args, output):
            if not self.allow_write:
                return output
            if self.context is None:
                raise RuntimeError("Enabled generation adapter lacks candidate context")
            slots, current, reference, action, reference_action = self.context
            self.grid = list(output.shape)
            candidate = output[:, slots]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                correction = self.layers[offset](candidate, current, reference, action, reference_action)
            result = output.clone()
            result[:, slots] = candidate + correction.to(candidate)
            return result
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.last_block.forward = self.original_last_forward
