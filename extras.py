"""Optional MossBridge inputs, translated to moss-server protocol v2."""
import math
from pathlib import Path
from uuid import uuid4

import folder_paths
import numpy as np
from PIL import Image

_EDIT = 'moss_image_edit_lora_rank_64_bf16.safetensors'
_RESIZES = ('crop', 'fit', 'stretch')


def _number(value, name, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name} must be a finite number')
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f'{name} out of range')
    return float(value)


def _model(category, name):
    if not isinstance(name, str) or not name or '\x00' in name or name not in folder_paths.get_filename_list(category):
        raise ValueError(f'Invalid {category} selection')
    # Check both the UI selection and its canonical location; do not trust API input
    # or a symlink inside a model directory pointing outside it.
    file = folder_paths.get_full_path(category, name)
    if not file:
        raise FileNotFoundError(f'Missing {category}/{name}')
    path = Path(file).resolve(strict=True)
    roots = [Path(root).resolve() for root in folder_paths.get_folder_paths(category)]
    if not path.is_file() or not any(path.is_relative_to(root) for root in roots):
        raise ValueError(f'Unsafe {category} selection')
    return str(path)


def _image(tensor, tmp, mask=False):
    if not hasattr(tensor, 'detach'):
        raise ValueError('Expected a ComfyUI image or mask tensor')
    arr = tensor.detach().cpu().numpy()
    if mask:
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim != 2:
            raise ValueError('Connect one grayscale mask, not a batch')
    else:
        if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[-1] != 3:
            raise ValueError('Connect one RGB image, not a batch')
        arr = arr[0]
    if not arr.shape[0] or not arr.shape[1] or not np.isfinite(arr).all():
        raise ValueError('Image contains empty or non-finite pixels')
    data = np.rint(np.clip(arr, 0, 1) * 255).astype(np.uint8)
    path = Path(tmp) / (uuid4().hex + '.png')
    Image.fromarray(data, 'L' if mask else 'RGB').save(path)
    return str(path), (arr.shape[1], arr.shape[0])


class MossBridgeLora:
    CATEGORY = 'MossBridge'
    RETURN_TYPES = ('MOSS_LORA',)
    FUNCTION = 'build'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'name': (folder_paths.get_filename_list('loras'),),
                             'strength': ('FLOAT', {'default': 1., 'min': -10., 'max': 10.})},
                'optional': {'previous': ('MOSS_LORA',)}}

    def build(self, name, strength, previous=None):
        if previous is not None and not isinstance(previous, list):
            raise ValueError('Invalid LoRA chain')
        chain = list(previous or []) + [{'name': name, 'strength': _number(strength, 'strength')}]
        if len(chain) > 64:
            raise ValueError('At most 64 LoRAs are allowed')
        _model('loras', name)
        return (chain,)


class MossBridgeImg2Img:
    CATEGORY = 'MossBridge'
    RETURN_TYPES = ('MOSS_SOURCE',)
    FUNCTION = 'build'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'image': ('IMAGE',), 'denoise_strength': ('FLOAT', {'default': .75, 'min': 0., 'max': 1.}),
                             'resize': (list(_RESIZES),)}}

    def build(self, image, denoise_strength=.75, resize='crop'):
        return ({'kind': 'img2img', 'image': image, 'denoise_strength': denoise_strength, 'resize': resize},)


class MossBridgeInpaint(MossBridgeImg2Img):
    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        inputs['required']['mask'] = ('MASK',)
        return inputs

    def build(self, image, mask, denoise_strength=.75, resize='crop'):
        return ({'kind': 'inpaint', 'image': image, 'mask': mask, 'denoise_strength': denoise_strength, 'resize': resize},)


class MossBridgeReference:
    CATEGORY = 'MossBridge'
    RETURN_TYPES = ('MOSS_SOURCE',)
    FUNCTION = 'build'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'image': ('IMAGE',), 'max_edge': ('INT', {'default': 512, 'min': 16, 'max': 2048, 'step': 16}),
                             'auto_edit_lora': ('BOOLEAN', {'default': True})}}

    def build(self, image, max_edge=512, auto_edit_lora=True):
        return ({'kind': 'reference', 'image': image, 'max_edge': max_edge, 'auto_edit_lora': auto_edit_lora},)


class MossBridgeControl:
    CATEGORY = 'MossBridge'
    RETURN_TYPES = ('MOSS_CONTROL',)
    FUNCTION = 'build'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'adapter': (folder_paths.get_filename_list('controlnet'),), 'image': ('IMAGE',),
                             'kind': (['depth', 'color', 'canny', 'pose', 'tile'],),
                             'strength': ('FLOAT', {'default': 1., 'min': 0., 'max': 10.}),
                             'start': ('FLOAT', {'default': 0., 'min': 0., 'max': 1.}),
                             'end': ('FLOAT', {'default': 1., 'min': 0., 'max': 1.}),
                             'lora_strength': ('FLOAT', {'default': 1., 'min': -10., 'max': 10.})}}

    def build(self, adapter, image, kind='depth', strength=1., start=0., end=1., lora_strength=1.):
        return (dict(adapter=adapter, image=image, kind=kind, strength=strength, start=start, end=end, lora_strength=lora_strength),)


def apply(params, tmp, lora=None, source=None, control=None):
    """Add validated extras to generation params; files live in the private tmp dir."""
    if not isinstance(params, dict):
        raise ValueError('params must be a dict')
    tmp = Path(tmp)
    if not tmp.is_dir():
        raise ValueError('tmp must be an existing private directory')
    updates = {}
    if lora is not None:
        if not isinstance(lora, list) or len(lora) > 64:
            raise ValueError('Invalid LoRA chain')
        updates['loras'] = []
        for entry in lora:
            if not isinstance(entry, dict) or set(entry) != {'name', 'strength'}:
                raise ValueError('Invalid LoRA entry')
            updates['loras'].append({'path': _model('loras', entry['name']), 'strength': _number(entry['strength'], 'LoRA strength')})
    if source is not None:
        if not isinstance(source, dict) or source.get('kind') not in ('img2img', 'inpaint', 'reference'):
            raise ValueError('Invalid source')
        kind = source['kind']
        image, size = _image(source.get('image'), tmp)
        if kind == 'reference':
            edge = source.get('max_edge', 512)
            if isinstance(edge, bool) or not isinstance(edge, int) or not 16 <= edge <= 2048:
                raise ValueError('Invalid reference max_edge')
            auto = source.get('auto_edit_lora', True)
            if not isinstance(auto, bool):
                raise ValueError('Invalid auto_edit_lora')
            updates['references'] = {'images': [image], 'max_edge': edge}
            if auto:
                edit = _model('loras', _EDIT)
                existing = updates.setdefault('loras', [])
                if not any(item['path'] == edit for item in existing):
                    if len(existing) >= 64:
                        raise ValueError('At most 64 LoRAs are allowed')
                    existing.append({'path': edit, 'strength': 1.})
        else:
            resize = source.get('resize', 'crop')
            if resize not in _RESIZES:
                raise ValueError('Invalid resize')
            updates.update(init_image=image, resize=resize,
                           denoise_strength=_number(source.get('denoise_strength', .75), 'denoise_strength', 0, 1))
            if kind == 'inpaint':
                mask, mask_size = _image(source.get('mask'), tmp, mask=True)
                if mask_size != size:
                    raise ValueError('Mask must have the same dimensions as the source image')
                updates.update(mask=mask, mask_encoding='u8')
    if control is not None:
        if not isinstance(control, dict):
            raise ValueError('Invalid control')
        kind = control.get('kind')
        if not isinstance(kind, str) or not kind or '\x00' in kind or len(kind) > 128:
            raise ValueError('Invalid control kind')
        start = _number(control.get('start', 0), 'control start', 0, 1)
        end = _number(control.get('end', 1), 'control end', 0, 1)
        if start > end:
            raise ValueError('Control start must not exceed end')
        adapter = _model('controlnet', control.get('adapter'))
        image, _ = _image(control.get('image'), tmp)
        updates['control'] = {'adapter': adapter, 'lora_strength': _number(control.get('lora_strength', 1), 'control LoRA strength'),
                              'images': [{'kind': kind, 'path': image, 'strength': _number(control.get('strength', 1), 'control strength', 0, 10), 'start': start, 'end': end}]}
    params.update(updates)


MAPPINGS = {c.__name__: c for c in (MossBridgeLora, MossBridgeImg2Img, MossBridgeInpaint, MossBridgeReference, MossBridgeControl)}
NAMES = {'MossBridgeLora': 'MOSS LoRA', 'MossBridgeImg2Img': 'MOSS Image to Image',
         'MossBridgeInpaint': 'MOSS Inpaint', 'MossBridgeReference': 'MOSS Reference Edit',
         'MossBridgeControl': 'MOSS Control'}
