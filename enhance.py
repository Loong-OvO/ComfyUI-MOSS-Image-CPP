"""Local MOSS prompt enhancement using ComfyUI's Qwen text generator."""
import re

from .engine import ENGINE

_MODEL = 'qwen3.5_9b_w4a8_gptq.safetensors'
_SYSTEM = (
    'Rewrite the user request as one clear, detailed image-generation caption. '
    'Support Chinese and English; use the language of the request. Preserve all '
    'specified subjects, spatial relationships, style and constraints. Preserve '
    'quoted text exactly, including spelling and language. Add only compatible '
    'visual details such as composition, lighting and texture. If an image is '
    'provided, use it as visual context while following the request. Output only '
    'the caption, without a heading, explanation or markdown.'
)
_QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”|「[^」\n]*」|『[^』\n]*』')


class Enhancer:
    CATEGORY = 'MossBridge'
    FUNCTION = 'run'
    RETURN_TYPES = ('STRING',)
    RETURN_NAMES = ('prompt',)
    DESCRIPTION = 'Enhance a prompt locally; the optional image is used only as LLM context.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'prompt': ('STRING', {'multiline': True, 'default': ''}),
            'enabled': ('BOOLEAN', {'default': True}),
            'seed': ('INT', {'default': 0, 'min': 0, 'max': 2**53 - 1,
                             'control_after_generate': False}),
        }, 'optional': {'image': ('IMAGE',)}}

    def run(self, prompt, enabled=True, seed=0, image=None, **kwargs):
        if not enabled or not prompt.strip():
            return (prompt,)

        # The separate native engine may retain GPU allocations between runs.
        ENGINE.close()
        from nodes import CLIPLoader
        from comfy_extras.nodes_textgen import TextGenerateV2

        if image is not None and (image.ndim != 4 or image.shape[0] != 1):
            raise ValueError('Connect a single reference image, not an image batch')
        clip = CLIPLoader().load_clip(_MODEL, type='moss_image', device='default')[0]

        sampling = {'sampling_mode': 'on', 'seed': seed, 'temperature': 0.7,
                    'top_k': 64, 'top_p': 0.95, 'min_p': 0.05,
                    'repetition_penalty': 1.0, 'presence_penalty': 0.0}
        result = TextGenerateV2.execute(
            clip, prompt, max_length=1024, sampling_mode=sampling,
            images={'image1': image} if image is not None else None,
            thinking=False, use_default_template=True, system_prompt=_SYSTEM,
        )
        text = result.args[0].strip()
        # Unload while the patcher is still alive, before C++ plans its arena.
        import comfy.model_management as mm
        if hasattr(mm, 'unload_model_and_clones'):
            mm.unload_model_and_clones(clip.patcher)
        else:
            mm.unload_all_models()
        # Avoid silently losing literal text intended to appear in the image.
        if not text or any(q not in text for q in _QUOTED.findall(prompt)):
            return (prompt,)
        return (text,)
