"""Value objects passed between graph nodes. No resident model handles."""
from dataclasses import dataclass

SAMPLERS = 'er_sde euler ab2 euler_ancestral heun dpmpp_2m dpmpp_2m_sde res_multistep dataspace'.split()
SCHEDULES = 'simple moss normal karras exponential beta sgm_uniform'.split()
DIT = 'moss_image_sft_int8_convrot.safetensors'
ENCODER = 'qwen3.5_9b_w4a8_gptq.safetensors'
VAE = 'flux2-vae_small.safetensors'


def size(width, height):
    if not all(256 <= n <= 4096 and n % 16 == 0 for n in (width, height)) or width * height > 4194304:
        raise ValueError('Use multiples of 16, 256–4096 per edge, up to 4 megapixels')
    return width, height


@dataclass(frozen=True)
class Model:
    dit: str = DIT
    encoder: str = ENCODER
    vae: str = VAE
    mode: str = 'balanced'
    tier: str = 'high'


@dataclass(frozen=True)
class Sampling:
    seed: int = 42
    steps: int = 25
    cfg: float = 2.5
    sampler: str = 'er_sde'
    scheduler: str = 'simple'

    def params(self):
        if self.sampler not in SAMPLERS or self.scheduler not in SCHEDULES:
            raise ValueError('Unsupported sampler or scheduler')
        return dict(seed=self.seed, steps=self.steps, cfg=self.cfg,
                    sampler=self.sampler, scheduler=self.scheduler)


@dataclass(frozen=True)
class Hires:
    enabled: bool = False
    scale: float = 1.5
    strength: float = .35
    steps: int = 0

    def options(self, width, height):
        if not self.enabled:
            return {}
        if not 1 < self.scale <= 4 or not 0 <= self.strength <= 1:
            raise ValueError('Invalid hires scale or strength')
        w, h = size(*(round(n * self.scale / 16) * 16 for n in (width, height)))
        if (w, h) == (width, height):
            raise ValueError('Increase scale: target rounds to the input dimensions')
        return dict(hires=dict(width=w, height=h, strength=self.strength, steps=self.steps))


@dataclass(frozen=True)
class Guidance:
    enabled: bool = False
    layers: str = '22'
    scale: float = 1.
    start: float = 0.
    stop: float = .5

    def options(self):
        if not self.enabled:
            return {}
        layers = [int(i.strip()) for i in self.layers.split(',')]
        if len(set(layers)) != len(layers) or not all(0 <= i < 42 for i in layers):
            raise ValueError('Use distinct MOSS layer numbers (0–41)')
        if not 0 <= self.start < self.stop <= 1:
            raise ValueError('Expected 0 <= start < stop <= 1')
        return dict(slg_layers=layers, slg_scale=self.scale, slg_start=self.start, slg_stop=self.stop)
