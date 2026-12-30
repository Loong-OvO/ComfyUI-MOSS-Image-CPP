# MOSS-Image C++ / CUDA for ComfyUI

[简体中文](README.zh-CN.md) · [Download v0.2.1](https://github.com/Loong-OvO/ComfyUI-MOSS-Image-CPP/releases/tag/v0.2.1) · [Example workflows](example_workflows)

Run [MOSS-Image SFT](https://github.com/OpenMOSS/MOSS-Image) with the **MossInfer C++ / CUDA backend** inside ComfyUI. A Python custom node sends requests to a local `moss-server` process over stdin/stdout and returns a standard `IMAGE` and a JSON timing string. No extra HTTP server. Keep your original PyTorch workflows alongside it.

**Linux / NVIDIA tested** on an RTX 3080 10 GB. Windows NVIDIA executable discovery is implemented, but Windows inference has not yet been tested. Not a CPU, AMD or multi-GPU backend. This is an independent integration, not an official OpenMOSS or ComfyUI release.

## v0.2.1 · Pick your workflow

Start with **05**. Download the JSON and drag it onto the ComfyUI canvas. Examples 05–08 use the newer nodes; 01–04 retain the legacy generator.

| Example | Use it for |
| --- | --- |
| [05 · Simple](example_workflows/05%20%E4%B8%80%E9%94%AE%E6%96%87%E7%94%9F%E5%9B%BE.json) | A single Python node, plus previews and Save Image. Start here for a quick render. |
| [06 · Modular](example_workflows/06%20%E6%A8%A1%E5%9D%97%E5%8C%96%E6%96%87%E7%94%9F%E5%9B%BE.json) | Connect Model Loader, Sampling (or Quality Preset), Prompt Enhancer, SLG and Hires Fix to Render. |
| [07 · Subgraph](example_workflows/07%20%E5%8F%AF%E5%B1%95%E5%BC%80%E5%AD%90%E5%9B%BE.json) | A compact panel exposing the main parameters. Open it to edit the same six modules as 06. |
| [08 · Refine](example_workflows/08%20%E7%8B%AC%E7%AB%8B%E7%B2%BE%E4%BF%AE.json) | Save a first pass and refine it separately. The first node keeps the engine warm for up to 30 seconds; Refine releases it. Reconnect to Load Image and supply a prompt to work on an existing PNG. |
| [01 · Chinese prompts](example_workflows/01%20%E4%B8%AD%E6%96%87%E6%96%87%E7%94%9F%E5%9B%BE.json) | Enter the subject above and exclusions below. For a quick start, try 05. |
| [02 · Poster layout](example_workflows/02%20%E6%8B%96%E6%A1%86%E5%88%86%E5%8C%BA%E6%B5%B7%E6%8A%A5.json) | Enable **Nodes 2.0** in the ComfyUI menu to draw boxes. Edit the scene in the upstream layout node. |
| [03 · Composition study](example_workflows/03%20%E6%B5%B7%E6%BB%A8%E5%B0%91%E5%A5%B3%E8%83%8C%E5%BD%B1.json) | Keep the framing and lighting, then change the subject or location. |
| [04 · Reference editing](example_workflows/04%20%E5%8F%82%E8%80%83%E5%9B%BE%E7%BC%96%E8%BE%91.json) | Select a local file in Load Image, then describe the change, e.g. “Turn the sky into a sunset.” |

![Expandable MOSS subgraph](docs/subgraph.png)

![Modular MOSS graph](docs/modular.png)

- **Prompt enhancement** uses ComfyUI’s local `TextGenerateV2` and the listed Qwen encoder, not an online API. It may change the language. Preview the result, or turn it off to use your exact wording. A hint image informs the caption only. Use Reference Edit for image editing. Older ComfyUI builds without MOSS text generation can disable enhancement. The enhancer releases any warm native engine before loading Qwen.
- **Hires Fix** is a native two-pass request. Start at 1.5×, strength 0.35. Zero second-pass steps inherits the first setting. Changing this setting regenerates the base. **Refine Image** instead uses img2img; with a fixed seed and a cached first pass, changing only refinement should not rerun the upstream nodes. Keep the saved original for reuse after a restart. Higher strength changes more of the image. Each pass must fit 256–4096 per side, multiples of 16, ≤ 4,194,304 pixels.
- **Model Loader** selects local compatible components; `min_memory` prioritizes low VRAM. Only the default SFT INT8/high configuration was tested. Sampling presets use 10/25/36 steps. Optional inputs accept chained LoRAs, one RGB source (img2img, inpainting with a matching mask, or reference editing) and experimental Control. White mask areas regenerate. Control requires a compatible MOSS adapter under `models/controlnet`; not tested with weights. A generic ControlNet checkpoint is not a substitute.
- These nodes compose **settings**, not PyTorch `MODEL` or `LATENT` tensors. One local C++ request performs sampling and VAE decoding. `info` includes actual dimensions and `timings_s`. Keep only one plugin copy. Examples 01–04 and `MossBridgeGenerate` remain available. Restart the backend after updating, then reload the browser. Run `python -m unittest discover -s tests` from the plugin folder for offline checks.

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

5. Restart ComfyUI. Search for **MOSS Image · C++ (MossBridge)** (`MossBridgeGenerate`) or drag an example JSON onto the canvas. Start with `05`, enter a prompt and run. No separate CLIP, VAE or KSampler node is needed.

## Missing `MossBridgeGenerate`?

**Restart the ComfyUI backend after installation.** Browser refresh alone cannot load a new Python node. Save your canvas, wait for the queue to empty, restart ComfyUI, then refresh the browser and reopen the workflow.

- Check `/api/object_info/MossBridgeGenerate` on your ComfyUI server. A response containing `MossBridgeGenerate` means the node is registered. If the tab still shows a placeholder, hard-refresh and reopen the JSON.
- If the response is `{}`, check the startup log for import errors. Ensure `__init__.py` is directly under `custom_nodes/ComfyUI-MOSS-Image-CPP/`, not inside a second nested folder, and custom nodes are enabled.
- If the node appears but execution fails, check `MOSS_SERVER_PATH`, the bundle and model files. The external engine is started on demand, not during node discovery.

### Prompt fields

In example 01 the upper box is the positive prompt and the lower box is the negative prompt. Both support multiple lines. Example 02 wires the positive input to the layout node, so edit the scene there. The negative field stays editable.

![MossBridge node showing both multiline prompt fields](docs/mossbridge-node.png)

## Legacy workflows

| Example | What to try |
| --- | --- |
| 01 · Text to image | Change the scene description and seed. |
| 02 · Layout poster | Move boxes in the native bounding-box editor. Requires recent ComfyUI layout nodes. |
| 03 · Coastal panorama | A wide 1344 × 768 illustration. |
| 04 · Image editing | Select a local source image and describe the change. Connecting `reference` activates the edit LoRA. |

Use multiples of 16, at most 4,194,304 pixels, and one reference image at a time. The preset uses `high`, `balanced`, `er_sde` and `simple`. Connect `info` to PreviewAny for timings. Set `keep_alive` to 0 to release the engine after generation, or 60 for a minute of reuse. Change the seed between runs so ComfyUI does not return a cached image. The node unloads cached PyTorch models before generation; wait for the idle timer before switching to another heavy model.

## Measurements, not a speed guarantee

One Linux RTX 3080 run, 1024 × 1024 poster, 25 steps, CFG 2.5, whole ComfyUI execution: **20.28 s** with a fresh engine and **17.02 s** with a reused engine and a different seed. The stock workflow took 23.57 s in a separate run. Backends differ in guidance and sampling; these are not controlled quality comparisons. The original four paths were exercised via the ComfyUI API, not through a Windows GUI.

## License & credits

[MIT](LICENSE) for this integration. No model weights or engine binaries are included. [MossInfer](https://github.com/AIGCPP/mossimage.cpp), [ComfyUI](https://github.com/Comfy-Org/ComfyUI), model assets and [upstream template references](https://github.com/Comfy-Org/workflow_templates) retain their own licenses. Use only trusted local binaries and weights.