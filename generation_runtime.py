"""Reuse the audited Cosmos entry points with explicit trainable graph scope."""
import copy
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
import yaml

from consequence_data import ConsequenceData
from consequence_cache import frozen_runtime
from consequence_interface import load_runtime, read_hdf_observation
from evidence_cache import real_rgb
from generation_models import GenerationAdapters

PROTOCOL = Path(__file__).with_name("generation_protocol.yaml")
CFG = yaml.safe_load(PROTOCOL.read_text())
ROOT = Path(CFG["output_root"])


def record(name, value):
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str))
    temporary.replace(path)


def map_tensors(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device).clone()
    if isinstance(value, dict):
        return {k: map_tensors(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [map_tensors(v, device) for v in value]
    return copy.deepcopy(value)


def save_torch(path, value):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


class Generator:
    def __init__(self, candidate):
        self.runtime = load_runtime(task=candidate["task"], language=candidate["language"])
        # The upstream loader resets these flags after gpu_entry(). Historical
        # inference set them again in its deterministic VAE wrapper. Apply the
        # same backend flags here without reseeding inside training encodes.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self.cfg, self.model, _, self.stats, self.utils = self.runtime
        self.frozen = frozen_runtime(self.runtime)
        self.versions = {f"{root}.{name}": p._version
                         for root, module in self.frozen.items() for name, p in module.named_parameters()}
        self.adapters = None
        self.state_cache = {}
        # The official inference experiment replaces the SDE constructor and
        # resets its sampling defaults. Restore the LIBERO training distribution
        # for base-loss noise only, preserving the inference SDE for sampling.
        from cosmos_policy.modules.hybrid_edm_sde import HybridEDMSDE
        self.training_sde = HybridEDMSDE(
            p_mean=1.3862943611198906, p_std=1.2, sigma_max=200, sigma_min=.01,
            hybrid_sigma_distribution=True, uniform_lower=1., uniform_upper=85.)

    def training_noise(self, shape, condition):
        inference_sde = self.model.sde
        self.model.sde = self.training_sde
        try:
            return self.model.draw_training_sigma_and_epsilon(shape, condition)
        finally:
            self.model.sde = inference_sde

    def normalized(self, raw):
        low, high = np.asarray(self.stats["actions_min"]), np.asarray(self.stats["actions_max"])
        return np.clip(2 * (raw - low) / np.maximum(high - low, 1e-8) - 1, -1, 1).astype(np.float32)

    @torch.no_grad()
    def state(self, candidate, persist=True):
        sid = candidate["state_id"]
        path = ROOT / "references" / (sid + ".pt")
        if sid in self.state_cache:
            return self.state_cache[sid]
        if path.exists():
            result = map_tensors(torch.load(path, map_location="cpu", weights_only=False), "cuda")
        else:
            if self.adapters:
                self.adapters.enabled = False
            obs = read_hdf_observation(candidate["observation_path"], candidate["t"])
            base = self.utils.get_action(self.cfg, self.model, self.stats, obs, candidate["language"],
                                         seed=195, num_denoising_steps_action=5,
                                         generate_future_state_and_value_in_parallel=False)
            batch = copy.deepcopy(base["data_batch"])
            batch["num_conditional_frames"] = self.model.config.min_num_conditional_frames + 1
            latent = base["generated_latent"].clone()
            # Reference action is read from the frozen policy's actual normalized slot.
            from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
            reference_action = self.utils.extract_action_chunk_from_latent_sequence(
                latent, action_shape=(16, 7), action_indices=batch["action_latent_idx"]).float().clamp(-1, 1)
            latent = replace_latent_with_action_chunk(latent, reference_action, batch["action_latent_idx"])
            reference_future = self.model.generate_samples_from_batch(
                copy.deepcopy(batch), n_sample=1, num_steps=1, seed=195,
                skip_vae_encoding=True, previous_generated_latent=latent,
                use_variance_scale=False)
            result = dict(batch=batch, latent=latent, reference_future=reference_future,
                          clean=base["orig_clean_latent_frames"].clone(),
                          indices=base["latent_indices"], reference_action=reference_action.float(),
                          policy_actions=np.asarray(base["actions"]))
            if persist:
                path.parent.mkdir(parents=True, exist_ok=True)
                save_torch(path, map_tensors(result, "cpu"))
        # A single-state RAM cache avoids retaining all video batches on GPU.
        self.state_cache = {sid: result}
        return result

    def slots(self, state):
        return [int(state["indices"]["future_image_latent_idx"]),
                int(state["indices"]["future_wrist_image_latent_idx"])]

    def attach(self, structure, state):
        if self.adapters:
            self.adapters.close()
        net = self.model.net
        width = net.model_channels
        ph, pt = net.patch_spatial, net.patch_temporal
        if pt != 1:
            raise RuntimeError("Temporal patching requires a reviewed slot mapping")
        self.adapters = GenerationAdapters(self.model, structure, width, 16 * ph * ph).cuda()
        return self.adapters

    def condition(self, state, action):
        from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
        batch = copy.deepcopy(state["batch"])
        injected = replace_latent_with_action_chunk(state["latent"].clone(), action, batch["action_latent_idx"])
        # Masked future values are zeroed so they cannot carry reference or true outcomes.
        injected[:, :, 5:] = 0
        fn = self.model.get_x0_fn_from_batch(batch, guidance=1.5, is_negative_prompt=False,
                                            skip_vae_encoding=True, previous_generated_latent=injected)
        closure = dict(zip(fn.__code__.co_freevars, [c.cell_contents for c in fn.__closure__]))
        condition = closure["condition"]
        slots = self.slots(state)
        idx = int(batch["action_latent_idx"].item())
        mask = condition.condition_video_input_mask_B_C_T_H_W
        if mask[:, :, slots].max() != 0 or mask[:, :, idx].min() != 1:
            raise RuntimeError("Future/action conditioning mask differs from audited interface")
        return condition, fn

    def set_context(self, state, action):
        if self.adapters:
            slots = self.slots(state)
            current_slots = [int(state["batch"]["current_image_latent_idx"].item()),
                             int(state["batch"]["current_wrist_image_latent_idx"].item())]
            current = state["clean"][:, :, current_slots].permute(0, 2, 1, 3, 4)
            reference = state["reference_future"][:, :, slots].permute(0, 2, 1, 3, 4)
            self.adapters.context = (slots, current, reference, action.float(), state["reference_action"])
            self.adapters.enabled = True

    def action(self, candidate):
        with h5py.File(candidate["path"], "r") as h:
            raw = h["actions"][candidate["t"]:candidate["future_t"]]
        return torch.from_numpy(self.normalized(raw))[None].cuda()

    @torch.no_grad()
    def target(self, candidate, state, persist=True):
        path = ROOT / "targets" / (candidate["candidate_id"] + ".pt")
        if path.exists():
            return torch.load(path, map_location="cuda", weights_only=True)
        video = state["batch"]["video"].clone()
        # get_action already normalized its batch in place. Maintain its actual range.
        rgb = real_rgb(candidate)
        for camera, slot in enumerate(self.slots(state)):
            start = 1 + (slot - 1) * 4
            image = torch.from_numpy(rgb[camera].copy()).permute(2, 0, 1).cuda()
            if video.dtype != torch.uint8:
                image = image.float() / 127.5 - 1
            video[:, :, start:start + 4] = image[None, :, None].to(video)
        encoded = self.model.encode(video.to(**self.model.tensor_kwargs))
        target = encoded[:, :, self.slots(state)].float()
        if persist:
            path.parent.mkdir(parents=True, exist_ok=True)
            save_torch(path, target.cpu())
        return target

    def denoise(self, state, action, noisy, sigma):
        condition, _ = self.condition(state, action)
        self.set_context(state, action)
        idx = int(state["batch"]["action_latent_idx"].item())
        expected = condition.gt_frames[:, :, idx] / self.model.config.sigma_data
        def check_input(module, args, kwargs):
            actual = kwargs["x_B_C_T_H_W"][:, :, idx]
            if not torch.equal(actual, expected.to(actual)):
                raise RuntimeError("External action changed before actual DiT input")
        handle = self.model.net.register_forward_pre_hook(check_input, with_kwargs=True)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model.denoise(noisy, sigma, condition).x0
        finally:
            handle.remove()

    def noise(self, state, seed):
        from cosmos_policy._src.imaginaire.utils import misc
        return misc.arch_invariant_rand(state["latent"].shape, torch.float32, "cuda", seed)

    @torch.no_grad()
    def generate(self, state, action, enabled=True):
        _, fn = self.condition(state, action)
        self.set_context(state, action)
        if self.adapters:
            self.adapters.enabled = enabled
        return self.model.sampler(fn, self.noise(state, 195) * self.model.sde.sigma_max,
                                  num_steps=1, sigma_max=self.model.sde.sigma_max,
                                  sigma_min=self.model.sde.sigma_min, solver_option="2ab")

    @torch.no_grad()
    def rgb(self, state, latent):
        pred = self.utils.get_future_images_from_generated_samples(
            self.model, latent.clone(), self.cfg, state["clean"], [0, 1, 4, 5],
            **{key: state["indices"][key] for key in (
                "future_wrist_image_latent_idx", "future_wrist_image2_latent_idx",
                "future_image_latent_idx", "future_image2_latent_idx")})
        return np.stack([pred["future_image"][0], pred["future_wrist_image"][0]])

    def check_frozen(self):
        changed = [f"{root}.{name}" for root, module in self.frozen.items()
                   for name, p in module.named_parameters()
                   if p.requires_grad or p.grad is not None or p._version != self.versions[f"{root}.{name}"]]
        if changed:
            raise RuntimeError(f"Frozen parameters changed: {changed[:8]}")
        return dict(parameters_unchanged=True, gradients_absent=True,
                    parameter_count=sum(p.numel() for module in self.frozen.values() for p in module.parameters()))
