"""ComfyUI nodes for the local MossInfer C++ engine."""
import json
from pathlib import Path
import tempfile
import time

import comfy.model_management as mm
from comfy.utils import ProgressBar
import folder_paths
import numpy as np
from PIL import Image
import torch

from .engine import ENGINE


def component(category, filename):
    file = folder_paths.get_full_path(category, filename)
    if not file:
        raise FileNotFoundError(f'Missing {category}/{filename}. See README.md')
    return str(Path(file).resolve())


def configuration():
    bundle = Path(folder_paths.models_dir) / 'mossinfer' / 'sft'
    if not bundle.is_dir():
        raise FileNotFoundError(f'Prepare the MossInfer bundle first: {bundle}')
    return dict(model=str(bundle.resolve()), tier='high', mode='balanced',
                dit_file=component('diffusion_models', 'moss_image_sft_int8_convrot.safetensors'),
                text_encoder_file=component('text_encoders', 'qwen3.5_9b_w4a8_gptq.safetensors'),
                vae_file=component('vae', 'flux2-vae_small.safetensors'))


class MossBridgeGenerate:
    CATEGORY = 'MossBridge'
    FUNCTION = 'render'
    RETURN_TYPES = ('IMAGE', 'STRING')
    RETURN_NAMES = ('image', 'info')
    DESCRIPTION = 'MOSS SFT via local moss-server. Connect one image for instruction editing. No remote API.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'prompt': ('STRING', {'multiline': True, 'default': ''}),
            'negative': ('STRING', {'multiline': True, 'default': ''}),
            'width': ('INT', {'default': 1024, 'min': 256, 'max': 4096, 'step': 16}),
            'height': ('INT', {'default': 1024, 'min': 256, 'max': 4096, 'step': 16}),
            'seed': ('INT', {'default': 42, 'min': 0, 'max': 2**53-1, 'control_after_generate': False}),
            'steps': ('INT', {'default': 25, 'min': 1, 'max': 100}),
            'cfg': ('FLOAT', {'default': 2.5, 'min': 0., 'max': 15., 'step': .1}),
            'keep_alive': ('INT', {'default': 0, 'min': 0, 'max': 600,
                                   'tooltip': 'Idle seconds before releasing the GPU. Use 0 when switching to PyTorch.'})},
            'optional': {'reference': ('IMAGE',)}}

    def render(self, prompt, negative, width, height, seed, steps, cfg, keep_alive, reference=None):
        if width % 16 or height % 16 or width * height > 4194304:
            raise ValueError('Use multiples of 16 up to 4 megapixels')
        if not prompt.strip():
            raise ValueError('Enter a prompt or editing instruction')
        config = configuration()
        bar = ProgressBar(100)
        def tick(fraction):
            mm.throw_exception_if_processing_interrupted()
            if fraction is not None:
                bar.update_absolute(max(0, min(100, int(fraction * 100))))

        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix='mossbridge-') as tmp:
            png = Path(tmp) / 'image.png'
            params = dict(prompt=prompt, negative_prompt=negative, width=width, height=height,
                          steps=steps, seed=seed, cfg=cfg, output=str(png), sampler='er_sde',
                          scheduler='simple', save_metadata=False)
            if reference is not None:
                if reference.ndim != 4 or reference.shape[0] != 1 or reference.shape[-1] < 3:
                    raise ValueError('Connect a single RGB image, not a batch')
                image = (reference[0, :, :, :3].detach().cpu().clamp(0, 1)*255).round().byte().numpy()
                ref = Path(tmp) / 'reference.png'
                Image.fromarray(image).save(ref)
                adapter = component('loras', 'moss_image_edit_lora_rank_64_bf16.safetensors')
                params.update(loras=[{'path': adapter, 'strength': 1.0}],
                              references={'images': [str(ref)], 'max_edge': 512})
            # No torch models are needed by this node. Free cached models before launching CUDA.
            mm.unload_all_models()
            mm.soft_empty_cache()
            result, warm = ENGINE.generate(config, params, keep_alive, tick)
            with Image.open(png) as im:
                pixels = torch.from_numpy(np.array(im.convert('RGB'), dtype=np.float32) / 255.).unsqueeze(0)
        info = dict(engine='MossInfer', warm=warm, seconds=round(time.monotonic()-start, 3),
                    seed=seed, steps=steps, width=width, height=height, warnings=result.get('warnings', []))
        return pixels, json.dumps(info, ensure_ascii=False)


NODE_CLASS_MAPPINGS = {'MossBridgeGenerate': MossBridgeGenerate}
NODE_DISPLAY_NAME_MAPPINGS = {'MossBridgeGenerate': 'MOSS Image · C++ (MossBridge)'}
