"""SDXL-Turbo + IP-Adapter ViT-H. Empty text only (no caption).

Uses stock diffusers __call__ + ip_adapter_image_embeds.
Embed shape MUST stay (B, 1, 1024) — a bare (1024,) breaks ImageProjection
(LayerNorm expects 2048 after reshape; you get the [1024,4,2] crash).
"""

from __future__ import annotations

import torch


def _as_ip_adapter_embeds(image_embeds: torch.Tensor, device, dtype) -> torch.Tensor:
    """Force (B, num_images=1, 1024) for diffusers IP-Adapter."""
    emb = image_embeds.detach().to(device=device, dtype=dtype)
    if emb.ndim == 1:
        # (1024,) -> (1, 1, 1024)
        emb = emb.view(1, 1, -1)
    elif emb.ndim == 2:
        # (B, 1024) -> (B, 1, 1024)
        if emb.shape[-1] != 1024:
            raise ValueError("expected last dim 1024, got {}".format(tuple(emb.shape)))
        emb = emb.unsqueeze(1)
    elif emb.ndim == 3:
        if emb.shape[-1] != 1024:
            raise ValueError("expected last dim 1024, got {}".format(tuple(emb.shape)))
    else:
        raise ValueError("bad image_embeds shape {}".format(tuple(emb.shape)))
    return emb.contiguous()


class Generator4Embeds:
    def __init__(
        self,
        num_inference_steps: int = 4,
        device: str = "cuda",
        sdxl_path: str = "stabilityai/sdxl-turbo",
        ip_adapter_repo: str = "h94/IP-Adapter",
        ip_adapter_subfolder: str = "sdxl_models",
        ip_adapter_weight: str = "ip-adapter_sdxl_vit-h.safetensors",
        ip_adapter_scale: float = 1.0,
    ) -> None:
        self.num_inference_steps = num_inference_steps
        self.dtype = torch.float16
        self.device = device

        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(
            sdxl_path,
            torch_dtype=torch.float16,
            variant="fp16",
        )
        pipe.to(device)

        # We already have CLIP ViT-H embeds from prior — do not load image encoder
        pipe.load_ip_adapter(
            ip_adapter_repo,
            subfolder=ip_adapter_subfolder,
            weight_name=ip_adapter_weight,
            image_encoder_folder=None,
        )
        pipe.set_ip_adapter_scale(ip_adapter_scale)

        # VAE slicing is OK (does not wipe IP-Adapter attn processors).
        # Do NOT enable_attention_slicing — that resets processors and breaks IP-Adapter.
        try:
            pipe.enable_vae_slicing()
        except Exception:
            pass

        self.pipe = pipe

    @torch.no_grad()
    def generate(self, image_embeds, text_prompt: str = "", generator=None):
        emb = _as_ip_adapter_embeds(image_embeds, self.device, self.dtype)
        # list length = number of IP-Adapters loaded (we load 1)
        out = self.pipe(
            prompt="" if not text_prompt else text_prompt,
            ip_adapter_image_embeds=[emb],
            num_inference_steps=self.num_inference_steps,
            guidance_scale=0.0,
            generator=generator,
        )
        return out.images[0]

    @torch.no_grad()
    def generate_dual(
        self,
        emb_global,
        emb_local,
        text_prompt: str = "",
        generator=None,
        mode: str = "blend",
        blend: float = 0.5,
        local_scale: float = 0.5,
    ):
        """R10-D IP-Adapter injection.

        mode='blend': L2-normalize((1-blend)*g + blend*l) then single inject
        mode='stack': (B,2,1024) multi-image embeds into one IP-Adapter
        mode='scale_blend': temporarily lower IP scale on blended embeds
        """
        import torch.nn.functional as F

        g = _as_ip_adapter_embeds(emb_global, self.device, self.dtype)  # B,1,1024
        l = _as_ip_adapter_embeds(emb_local, self.device, self.dtype)
        g1 = F.normalize(g.float(), dim=-1)
        l1 = F.normalize(l.float(), dim=-1)
        mode = mode.lower()
        if mode == "stack":
            emb = torch.cat([g1, l1], dim=1).to(dtype=self.dtype)  # B,2,1024
        elif mode == "scale_blend":
            emb = F.normalize((1.0 - blend) * g1 + blend * l1, dim=-1).to(dtype=self.dtype)
            self.pipe.set_ip_adapter_scale(float(local_scale))
        else:  # blend
            emb = F.normalize((1.0 - blend) * g1 + blend * l1, dim=-1).to(dtype=self.dtype)
        out = self.pipe(
            prompt="" if not text_prompt else text_prompt,
            ip_adapter_image_embeds=[emb],
            num_inference_steps=self.num_inference_steps,
            guidance_scale=0.0,
            generator=generator,
        )
        if mode == "scale_blend":
            self.pipe.set_ip_adapter_scale(1.0)
        return out.images[0]

    def enable_custom_ip_loop(self):
        """Bind models.recon_sdxl_pipeline.generate_ip_adapter_embeds (per-step embeds)."""
        from models.recon_sdxl_pipeline import generate_ip_adapter_embeds

        self.pipe.generate_ip_adapter_embeds = generate_ip_adapter_embeds.__get__(
            self.pipe
        )
        self._custom_ip_loop = True

    @torch.no_grad()
    def generate_dynamic(
        self,
        cond_fn,
        text_prompt: str = "",
        generator=None,
        step_diagnostics: list = None,
    ):
        """R12: cond_fn(step_i, t) -> (B,1024) or (B,1,1024); updates each denoise step.

        Always feeds IP-Adapter as (B, 1, 1024). Do NOT squeeze to (1024,) —
        that triggers ImageProjection LayerNorm crash [1024,4,2].
        """
        if not getattr(self, "_custom_ip_loop", False):
            self.enable_custom_ip_loop()

        def _fn(i, t):
            h = cond_fn(i, t)
            emb = _as_ip_adapter_embeds(h, self.device, self.dtype)  # (B,1,1024)
            if emb.ndim != 3 or emb.shape[-1] != 1024:
                raise ValueError(
                    "IP embeds must be (B,1,1024), got {}".format(tuple(emb.shape))
                )
            return emb

        diag = step_diagnostics if step_diagnostics is not None else []
        out = self.pipe.generate_ip_adapter_embeds(
            prompt="" if not text_prompt else text_prompt,
            ip_adapter_embeds_fn=_fn,
            step_diagnostics=diag,
            num_inference_steps=self.num_inference_steps,
            guidance_scale=0.0,
            generator=generator,
        )
        return out.images[0]
