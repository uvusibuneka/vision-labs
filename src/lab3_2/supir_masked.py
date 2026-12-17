"""SUPIR с восстановлением только внутри маски.

Загружает SUPIR из ``supir_root`` (ожидается структура репозитория SUPIR:
``options/SUPIR_v0.yaml``, ``SUPIR/util.py``, ``sgm/``), строит sampler
``MaskedRestoreEDMSampler`` — RestoreEDMSampler, который после каждого шага
возвращает латент вне маски к эталонному значению — и восстанавливает
изображение по маске.
"""

from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sgm.modules.diffusionmodules.sampling import RestoreEDMSampler
from sgm.util import instantiate_from_config


class MaskedRestoreEDMSampler(RestoreEDMSampler):
    """RestoreEDMSampler, который сохраняет латент вне маски неизменным.

    После каждого шага сэмплера (при заданных ``mask`` и ``z_ref``) пиксели
    вне маски возвращаются к ``z_ref + sigma_next * eps`` — то есть к тому
    же шумному латенту, из которого стартовал сэмплер; внутри маска
    пропускает сгенерированные SUPIR детали.
    """

    def __call__(
        self,
        denoiser,
        x,
        cond,
        uc=None,
        num_steps=None,
        x_center=None,
        control_scale=1.0,
        use_linear_control_scale=False,
        control_scale_start=0.0,
        mask=None,
        z_ref=None,
    ):
        x, s_in, sigmas, num_sigmas, cond, uc = self.prepare_sampling_loop(x, cond, uc, num_steps)
        eps = torch.randn_like(x)

        for index in self.get_sigma_gen(num_sigmas):
            gamma = (
                min(self.s_churn / (num_sigmas - 1), 2**0.5 - 1)
                if self.s_tmin <= sigmas[index] <= self.s_tmax
                else 0.0
            )
            x = self.sampler_step(
                s_in * sigmas[index],
                s_in * sigmas[index + 1],
                denoiser,
                x,
                cond,
                uc,
                gamma,
                x_center,
                control_scale=control_scale,
                use_linear_control_scale=use_linear_control_scale,
                control_scale_start=control_scale_start,
            )
            if mask is not None and z_ref is not None:
                sigma_next = s_in * sigmas[index + 1]
                reference = z_ref + sigma_next.to(z_ref.dtype) * eps.to(z_ref.dtype)
                keep = mask.to(x.dtype)
                x = keep * x + (1.0 - keep) * reference.to(x.dtype)
        return x


class SupirMaskedRestorer:
    def __init__(
        self,
        supir_root: str | Path,
        weights_dir: str | Path,
        device: str = "cuda",
        half_precision: bool = True,
    ) -> None:
        self.supir_root = Path(supir_root).resolve()
        self.weights_dir = Path(weights_dir).resolve()
        self.device = device
        self.half_precision = half_precision
        self._model = None

    def load(self) -> None:
        from omegaconf import OmegaConf
        from SUPIR.util import convert_dtype, create_SUPIR_model

        config = OmegaConf.load(self.supir_root / "options" / "SUPIR_v0.yaml")
        config.SDXL_CKPT = str(self.weights_dir / "sd_xl_base_1.0_0.9vae.safetensors")
        config.SUPIR_CKPT_Q = str(self.weights_dir / "SUPIR-v0Q.ckpt")
        config.SUPIR_CKPT_F = None
        config.SUPIR_CKPT = None
        config.model.params.first_stage_config.params.ddconfig.attn_type = "vanilla"
        resolved = self.weights_dir / "supir_v0_resolved.yaml"
        OmegaConf.save(config, resolved)

        model = create_SUPIR_model(str(resolved), SUPIR_sign="Q")
        model.ae_dtype = convert_dtype("bf16")
        model.model.dtype = convert_dtype("fp16")
        if self.half_precision:
            model = model.half()
        self._model = model.to(self.device).eval()

    @torch.no_grad()
    def restore(
        self,
        lq_rgb: np.ndarray,
        mask: np.ndarray,
        prompt: str,
        negative_prompt: str = "",
        scale: int = 4,
        steps: int = 50,
        cfg_scale: float = 4.0,
        cfg_scale_start: float = 1.0,
        control_scale: float = 1.0,
        restoration_scale: float = 4.0,
        s_churn: float = 5.0,
        s_noise: float = 1.01,
        color_fix: str = "Wavelet",
        seed: int = 1234,
    ) -> np.ndarray:
        """Восстановление одного изображения: LR + маска -> RGB-результат.

        Маска действует в двух местах: в латенте сэмплер держит область вне
        маски фиксированной, а после декодирования изображение вне маски
        заменяется на bicubic-апскейл LR — так нулевая маска даёт попиксельно
        тот же результат, что и baseline.
        """
        if self._model is None:
            raise RuntimeError("call load() before restore()")
        from SUPIR.util import PIL2Tensor, Tensor2PIL

        _seed(seed)
        lq_pil = Image.fromarray(lq_rgb)
        x, target_h, target_w = PIL2Tensor(lq_pil, scale, 0)
        x = x.unsqueeze(0).to(self.device)[:, :3]

        model = self._model
        control = model.encode_first_stage_with_denoise(x, use_sample=False)
        mask_model = _resize_mask(mask, control.shape[-2:], self.device)
        mask_image = _resize_mask(mask, x.shape[-2:], self.device)
        stage1 = model.decode_first_stage(control)
        center = model.encode_first_stage(stage1)
        reference = model.encode_first_stage(x)

        condition, unconditional = model.prepare_condition(
            control, [prompt], "", negative_prompt, 1
        )

        def denoiser(inp, sigma, cond, strength):
            return model.denoiser(model.model, inp, sigma, cond, strength)

        sampler = _make_sampler(
            model,
            steps=steps,
            cfg_scale=cfg_scale,
            cfg_scale_start=cfg_scale_start,
            restoration_scale=restoration_scale,
            s_churn=s_churn,
            s_noise=s_noise,
        )
        latent = sampler(
            denoiser,
            torch.randn_like(control),
            cond=condition,
            uc=unconditional,
            x_center=center,
            control_scale=control_scale,
            mask=mask_model,
            z_ref=reference,
        )
        samples = model.decode_first_stage(latent)

        if color_fix == "Wavelet":
            from SUPIR.utils.colorfix import wavelet_reconstruction

            samples = wavelet_reconstruction(samples, stage1)
        elif color_fix == "AdaIn":
            from SUPIR.utils.colorfix import adaptive_instance_normalization

            samples = adaptive_instance_normalization(samples, stage1)

        samples = mask_image * samples + (1.0 - mask_image) * x
        image = np.asarray(Tensor2PIL(samples[0], target_h, target_w))
        base = np.asarray(lq_pil.resize((target_w, target_h), Image.BICUBIC))
        resized_mask = _resize_mask(mask, (target_h, target_w), "cpu")[0, 0].numpy()
        resized_mask = resized_mask[:, :, None]
        image = resized_mask * image + (1.0 - resized_mask) * base
        return np.clip(image, 0, 255).round().astype(np.uint8)


def _make_sampler(
    model,
    *,
    steps: int,
    cfg_scale: float,
    cfg_scale_start: float,
    restoration_scale: float,
    s_churn: float,
    s_noise: float,
):
    """Клонирует sampler_config модели и подменяет сэмплер на наш MaskedRestoreEDMSampler."""
    config = copy.deepcopy(model.sampler_config)
    config.target = "lab3_2.supir_masked.MaskedRestoreEDMSampler"
    config.params.num_steps = steps
    config.params.restore_cfg = restoration_scale
    config.params.s_churn = s_churn
    config.params.s_noise = s_noise
    config.params.guider_config.params.scale_min = cfg_scale
    config.params.guider_config.params.scale = cfg_scale_start
    return instantiate_from_config(config)


def _resize_mask(mask: np.ndarray, size: tuple[int, int], device) -> torch.Tensor:
    """Маска 0/1 -> бинарный тензор [1,1,H,W] нужного разрешения (area-ресайз, порог 0.5)."""
    tensor = torch.from_numpy(np.ascontiguousarray(mask, dtype=np.float32))
    tensor = tensor[None, None].to(device)
    tensor = torch.nn.functional.interpolate(tensor, size=size, mode="area")
    return (tensor > 0.5).to(torch.float32)


def _seed(seed: int) -> None:
    """Фиксирует зерно во всех источниках случайности (random, numpy, torch, cuda)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
