# MOSS-Image C++ / CUDA for ComfyUI

[简体中文](README.zh-CN.md) · [Download v0.1.0](https://github.com/Loong-OvO/ComfyUI-MOSS-Image-CPP/releases/tag/v0.1.0) · [Example workflows](example_workflows)

Run [MOSS-Image SFT](https://github.com/OpenMOSS/MOSS-Image) with the **MossInfer C++ / CUDA backend** inside ComfyUI. A Python custom node sends requests to a local `moss-server` process over stdin/stdout and returns a standard `IMAGE` and a JSON timing string. No extra HTTP server. Keep your original PyTorch workflows alongside it.

**Linux / NVIDIA tested** on an RTX 3080 10 GB. Windows NVIDIA executable discovery is implemented, but Windows inference has not yet been tested. Not a CPU, AMD or multi-GPU backend. This is an independent integration, not an official OpenMOSS or ComfyUI release.

## Install

1. From your ComfyUI directory:

   ```sh
   git clone https://github.com/Loong-OvO/ComfyUI-MOSS-Image-CPP.git custom_nodes/ComfyUI-MOSS-Image-CPP
   ```

   Alternatively extract the release ZIP into `custom_nodes`. Install only one copy: the original `ComfyUI-MossBridge` development folder registers the same node. No additional pip packages are required beyond ComfyUI.
2. Install the appropriate [MossInfer 2.4.0 release](https://github.com/AIGCPP/mossimage.cpp/releases/tag/v2.4.0) for your GPU driver and OS. Keep `bin` and its libraries together. Set `MOSS_SERVER_PATH` in the process that launches ComfyUI, or add the trusted binary directory to PATH.

   ```bash
   export MOSS_SERVER_PATH=/opt/mossinfer/bin/moss-server
   ```
   ```powershell
   $env:MOSS_SERVER_PATH='D:\MossInfer\bin\moss-server.exe'
   ```
3. Download or reuse these [Comfy-Org components](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main) under your actual ComfyUI models directory (about 13.30 GB with editing):

```
diffusion_models/moss_image_sft_int8_convrot.safetensors
text_encoders/qwen3.5_9b_w4a8_gptq.safetensors
vae/flux2-vae_small.safetensors
loras/moss_image_edit_lora_rank_64_bf16.safetensors  # editing only
mossinfer/sft/                                      # bundle metadata and tokenizer
```

4. Prepare the small bundle from the ComfyUI root. This fetches only tokenizer and configuration files from ModelScope, verifies SHA-256, and refuses to overwrite conflicting files. Replace `models` if using an external models directory.

   ```sh
   python custom_nodes/ComfyUI-MOSS-Image-CPP/tools/prepare_moss_bundle.py models/mossinfer/sft
   ```

5. Restart ComfyUI. Search for **MOSS Image · C++ (MossBridge)** (`MossBridgeGenerate`) or drag an example JSON onto the canvas. Start with `01`, enter a prompt and run. No separate CLIP, VAE or KSampler node is needed.

## Workflows

| Example | What to try |
| --- | --- |
| 01 · Text to image | Change the scene description and seed. |
| 02 · Layout poster | Move boxes in the native bounding-box editor. Requires recent ComfyUI layout nodes. |
| 03 · Coastal panorama | A wide 1344 × 768 illustration. |
| 04 · Image editing | Select a local source image and describe the change. Connecting `reference` activates the edit LoRA. |

Use multiples of 16, at most 4,194,304 pixels, and one reference image at a time. The preset uses `high`, `balanced`, `er_sde` and `simple`. Connect `info` to PreviewAny for timings. Set `keep_alive` to 0 to release the engine after generation, or 60 for a minute of reuse. Change the seed between runs so ComfyUI does not return a cached image. The node unloads cached PyTorch models before generation; wait for the idle timer before switching to another heavy model.

## Measurements, not a speed guarantee

One Linux RTX 3080 run, 1024 × 1024 poster, 25 steps, CFG 2.5, whole ComfyUI execution: **20.28 s** with a fresh engine and **17.02 s** with a reused engine and a different seed. The stock workflow took 23.57 s in a separate run. Backends differ in guidance and sampling; these are not controlled quality comparisons. All four paths were exercised via the ComfyUI API, not through a Windows GUI.

## License & credits

[MIT](LICENSE) for this integration. No model weights or engine binaries are included. [MossInfer](https://github.com/AIGCPP/mossimage.cpp), [ComfyUI](https://github.com/Comfy-Org/ComfyUI), model assets and [upstream template references](https://github.com/Comfy-Org/workflow_templates) retain their own licenses. Use only trusted local binaries and weights.
