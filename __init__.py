"""MOSS Image C++: single node, composable graph and v0.1 compatibility."""
import gc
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
from .enhance import Enhancer
from . import extras
from .settings import (Model, Sampling, Hires, Guidance, size, DIT, ENCODER, VAE,
                       SAMPLERS, SCHEDULES)


def component(category, filename):
    if filename not in folder_paths.get_filename_list(category):
        raise FileNotFoundError(f'Missing {category}/{filename}. See README.md')
    return str(Path(folder_paths.get_full_path_or_raise(category, filename)).resolve())


def configuration(model):
    bundle = Path(folder_paths.models_dir) / 'mossinfer' / 'sft'
    if not bundle.is_dir():
        raise FileNotFoundError(f'Prepare the MossInfer bundle first: {bundle}')
    return dict(model=str(bundle.resolve()), tier=model.tier, mode=model.mode,
                dit_file=component('diffusion_models', model.dit),
                text_encoder_file=component('text_encoders', model.encoder),
                vae_file=component('vae', model.vae))


def integer(default, lo, hi, **kw):
    return ('INT', dict(default=default, min=lo, max=hi, **kw))


def decimal(default, lo=0., hi=1., step=.01):
    return ('FLOAT', dict(default=default, min=lo, max=hi, step=step))


def flag(default=False):
    return ('BOOLEAN', {'default': default})


def seed(value):
    return integer(value, 0, 2**53-1, control_after_generate=False)


def text():
    return ('STRING', {'multiline': True, 'default': ''})


def canvas():
    return {k: integer(1024, 256, 4096, step=16) for k in ('width', 'height')}


def keep():
    return integer(0, 0, 600, tooltip='GPU idle seconds. Use 0 when alternating with PyTorch.')


def sampling_inputs():
    return dict(seed=seed(42), steps=integer(25, 1, 100), cfg=decimal(2.5, 0., 15., .1),
                sampler=(SAMPLERS,), scheduler=(SCHEDULES,))


def model_menu(folder, default):
    names = folder_paths.get_filename_list(folder)
    return (sorted(names, key=lambda x: x != default) or [default],)


class SettingsNode:
    CATEGORY = 'MossBridge/Settings'
    FUNCTION = 'build'

    def build(self, **kwargs):
        return (self.value_type(**kwargs),)


class ModelNode(SettingsNode):
    RETURN_TYPES = ('MOSS_MODEL',)
    RETURN_NAMES = ('model',)
    value_type = Model
    DESCRIPTION = 'Select MOSS-compatible weights. Loading is deferred until Render.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': dict(dit=model_menu('diffusion_models', DIT),
                                 encoder=model_menu('text_encoders', ENCODER),
                                 vae=model_menu('vae', VAE),
                                 mode=(['balanced', 'min_memory', 'max_speed'],),
                                 tier=(['high', 'reference', 'turbo'],))}


class SamplingNode(SettingsNode):
    RETURN_TYPES = ('MOSS_SAMPLING',)
    RETURN_NAMES = ('sampling',)
    value_type = Sampling

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': sampling_inputs()}


class HiresNode(SettingsNode):
    RETURN_TYPES = ('MOSS_HIRES',)
    RETURN_NAMES = ('hires',)
    value_type = Hires
    DESCRIPTION = 'Native second pass. Steps 0 inherits the first pass; scale rounds to 16 px.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': dict(enabled=flag(), scale=decimal(1.5, 1.05, 4., .05),
                                 strength=decimal(.35), steps=integer(0, 0, 100))}


class SLGNode(SettingsNode):
    RETURN_TYPES = ('MOSS_SLG',)
    RETURN_NAMES = ('slg',)
    value_type = Guidance

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': dict(enabled=flag(), layers=('STRING', {'default': '22'}),
                                 scale=decimal(1., 0., 10., .1), start=decimal(0.), stop=decimal(.5))}


class Render:
    CATEGORY = 'MossBridge'
    FUNCTION = 'render'
    RETURN_TYPES = ('IMAGE', 'STRING')
    RETURN_NAMES = ('image', 'info')
    DESCRIPTION = 'Combine MOSS settings and render on a single local CUDA device.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': dict(model=('MOSS_MODEL',), sampling=('MOSS_SAMPLING',),
                                 prompt=text(), negative=text(), **canvas(), keep_alive=keep()),
                'optional': dict(hires=('MOSS_HIRES',), slg=('MOSS_SLG',), lora=('MOSS_LORA',),
                                 source=('MOSS_SOURCE',), control=('MOSS_CONTROL',))}

    def render(self, model, sampling, prompt, negative, width, height, keep_alive,
               hires=None, slg=None, lora=None, source=None, control=None):
        start = time.monotonic()
        size(width, height)
        if not prompt.strip():
            raise ValueError('Enter a prompt or editing instruction')
        params = dict(prompt=prompt, negative_prompt=negative, width=width, height=height,
                      save_metadata=False, **sampling.params(), **(slg or Guidance()).options(),
                      **(hires or Hires()).options(width, height))
        config = configuration(model)
        bar = ProgressBar(100)

        def tick(fraction):
            mm.throw_exception_if_processing_interrupted()
            if fraction is not None:
                bar.update_absolute(max(0, min(100, int(fraction * 100))))

        with tempfile.TemporaryDirectory(prefix='mossbridge-') as tmp:
            png = Path(tmp) / 'image.png'
            extras.apply(params, Path(tmp), lora=lora, source=source, control=control)
            params['output'] = str(png)
            mm.unload_all_models()
            gc.collect()
            mm.soft_empty_cache()
            result, warm = ENGINE.generate(config, params, keep_alive, tick)
            with Image.open(png) as im:
                w, h = im.size
                pixels = torch.from_numpy(np.array(im.convert('RGB'), dtype=np.float32) / 255.).unsqueeze(0)
        info = dict(engine='MossInfer', warm=warm, seconds=round(time.monotonic()-start, 3),
                    width=w, height=h, **sampling.params(), hires=params.get('hires'),
                    warnings=result.get('warnings', []))
        report = result.get('report') or {}
        info['timings_s'] = report.get('timings_s', {})
        return pixels, json.dumps(info, ensure_ascii=False)


class Refine:
    CATEGORY = 'MossBridge'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'STRING')
    RETURN_NAMES = ('image', 'info')
    DESCRIPTION = 'A separate img2img pass on an existing image. Does not rerun a cached first pass.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': dict(image=('IMAGE',), prompt=text(), negative=text(),
                                 scale=decimal(1.5, 1., 4., .05), strength=decimal(.35),
                                 **sampling_inputs(), keep_alive=keep()),
                'optional': {'model': ('MOSS_MODEL',), 'lora': ('MOSS_LORA',)}}

    def run(self, image, prompt, negative, scale, strength, seed, steps, cfg,
            sampler, scheduler, keep_alive, model=None, lora=None):
        h, w = image.shape[1:3]
        width, height = size(*(round(v * scale / 16) * 16 for v in (w, h)))
        source = extras.MossBridgeImg2Img().build(image, strength, 'fit')[0]
        sample = Sampling(seed, steps, cfg, sampler, scheduler)
        return Render().render(model or Model(), sample, prompt, negative, width, height,
                               keep_alive, source=source, lora=lora)


class Simple:
    CATEGORY = 'MossBridge'
    FUNCTION = 'run'
    RETURN_TYPES = ('IMAGE', 'STRING', 'STRING')
    RETURN_NAMES = ('image', 'prompt', 'info')
    DESCRIPTION = 'One-node MOSS SFT. Hint image is for Qwen prompt expansion only, not editing.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': dict(prompt=text(), negative=text(), enhance=flag(True), enhance_seed=seed(0),
                                 **canvas(), **sampling_inputs(), slg=flag(), hires=flag(),
                                 scale=decimal(1.5, 1.05, 4., .05), strength=decimal(.35), keep_alive=keep()),
                'optional': {'hint': ('IMAGE',)}}

    def run(self, prompt, negative, enhance, enhance_seed, width, height, seed, steps, cfg,
            sampler, scheduler, slg, hires, scale, strength, keep_alive, hint=None):
        start = time.monotonic()
        size(width, height)
        high = Hires(hires, scale, strength)
        high.options(width, height)
        final = Enhancer().run(prompt, enhance, enhance_seed, image=hint)[0]
        sample = Sampling(seed, steps, cfg, sampler, scheduler)
        image, info = Render().render(Model(), sample, final, negative, width, height,
                                      keep_alive, high, Guidance(slg))
        details = json.loads(info)
        details['total_seconds'] = round(time.monotonic() - start, 3)
        return image, final, json.dumps(details, ensure_ascii=False)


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
        source = None
        if reference is not None:
            source = extras.MossBridgeReference().build(reference[..., :3])[0]
        return Render().render(Model(), Sampling(seed, steps, cfg), prompt, negative,
                               width, height, keep_alive, source=source)


class Presets(SettingsNode):
    RETURN_TYPES = ('MOSS_SAMPLING',)
    RETURN_NAMES = ('sampling',)
    PRESETS = {'draft': 10, 'standard': 25, 'fine': 36}

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': dict(quality=(list(cls.PRESETS), {'default': 'standard'}), seed=seed(42))}

    def build(self, quality, seed):
        return (Sampling(seed, self.PRESETS[quality]),)


NODE_CLASS_MAPPINGS = {
    'MossBridgeGenerate': MossBridgeGenerate, 'MossBridgeSimple': Simple,
    'MossBridgeEnhance': Enhancer, 'MossBridgeModel': ModelNode,
    'MossBridgeSampling': SamplingNode, 'MossBridgeHires': HiresNode,
    'MossBridgeSLG': SLGNode, 'MossBridgeRender': Render,
    'MossBridgeRefine': Refine, 'MossBridgePreset': Presets, **extras.MAPPINGS,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    'MossBridgeGenerate': 'MOSS Image · C++ (MossBridge)',
    'MossBridgeSimple': 'MOSS · Simple C++', 'MossBridgeEnhance': 'MOSS · Prompt Enhancer',
    'MossBridgeModel': 'MOSS · Model Loader', 'MossBridgeSampling': 'MOSS · Sampling',
    'MossBridgeHires': 'MOSS · Hires Fix', 'MossBridgeSLG': 'MOSS · Skip Layer Guidance',
    'MossBridgeRefine': 'MOSS · Refine Image',
    'MossBridgeRender': 'MOSS · Render C++', 'MossBridgePreset': 'MOSS · Quality Preset',
    **extras.NAMES,
}
