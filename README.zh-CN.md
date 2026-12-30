# MOSS-Image C++ / CUDA · ComfyUI 插件

[English](README.md) · [下载 v0.2.1](https://github.com/Loong-OvO/ComfyUI-MOSS-Image-CPP/releases/tag/v0.2.1) · [八套示例](example_workflows)

在 ComfyUI 里调用 **MossInfer 的 C++ / CUDA 引擎**。Python 节点负责参数、进度和图像传递，推理由本地 `moss-server` 完成，不额外开放端口。可与原版 PyTorch 工作流共存，不需要再下载一整套模型。

已在 Linux、RTX 3080 10 GB 上通过 API 实测。Windows 已适配可执行文件路径，但尚未实机验证。仅面向 NVIDIA 单卡。这是独立社区插件。

## v0.2.1 · 选哪套工作流

第一次用先下载 **05** 的 JSON，拖入 ComfyUI 画布。05–08 使用新版节点，01–04 保留旧版生成节点。

| 示例 | 适合场景 |
| --- | --- |
| [05 一键文生图](example_workflows/05%20%E4%B8%80%E9%94%AE%E6%96%87%E7%94%9F%E5%9B%BE.json) | 一个生成节点，旁边预览实际提示词、用时和图片。 |
| [06 模块化文生图](example_workflows/06%20%E6%A8%A1%E5%9D%97%E5%8C%96%E6%96%87%E7%94%9F%E5%9B%BE.json) | 模型、采样、扩写、SLG、高清重绘分开接入生成器，采样设置可换成画质预设。 |
| [07 可展开子图](example_workflows/07%20%E5%8F%AF%E5%B1%95%E5%BC%80%E5%AD%90%E5%9B%BE.json) | 外面是简洁控制面板，打开子图就能调整 06 的六个模块。 |
| [08 独立精修](example_workflows/08%20%E7%8B%AC%E7%AB%8B%E7%B2%BE%E4%BF%AE.json) | 分别保存原图和精修图。首轮保留引擎 30 秒供下游复用，精修完成即释放。也可改接「加载图像」，另填提示词处理已有图片。 |
| [01 中文文生图](example_workflows/01%20%E4%B8%AD%E6%96%87%E6%96%87%E7%94%9F%E5%9B%BE.json) | 在生成节点上方填写想画的内容，下方填写要避免的内容。首次试跑也可直接用 05。 |
| [02 拖框分区海报](example_workflows/02%20%E6%8B%96%E6%A1%86%E5%88%86%E5%8C%BA%E6%B5%B7%E6%8A%A5.json) | 先在 ComfyUI 菜单开启 **Nodes 2.0**，才能在「创建边界框」里拖框。场景描述在上游排版节点修改。 |
| [03 海滨少女背影](example_workflows/03%20%E6%B5%B7%E6%BB%A8%E5%B0%91%E5%A5%B3%E8%83%8C%E5%BD%B1.json) | 这是构图示例。保留景别与光线描述，替换人物或地点，就能对比不同主题。 |
| [04 参考图编辑](example_workflows/04%20%E5%8F%82%E8%80%83%E5%9B%BE%E7%BC%96%E8%BE%91.json) | 先在「加载图像」选择本地图片，再把正向提示词改为编辑指令，例如“把天空改成晚霞”。 |

![可展开控制面板](docs/subgraph.png)

![模块化工作流](docs/modular.png)

- **智能扩写**默认开，调用 ComfyUI 本地 `TextGenerateV2` 和下列 Qwen 编码器，可能改用英文描述。可以预览最终提示词；想逐字使用原文就关闭扩写。扩写参考图只影响描述，要直接编辑图片请用「参考图编辑」。旧版 ComfyUI 缺少相应文本生成能力时可关闭扩写。启用扩写会先释放常驻的 C++ 引擎，避免与 Qwen 争用显存。
- **高清二次重绘**默认关。建议从 1.5 倍、强度 0.35 开始，二次步数 0 表示沿用首轮。它在同一请求里画两遍，改参数会重跑原图。**独立精修**则单独使用图生图：固定种子且上游缓存仍在时，只改精修参数不重跑首轮。重启前保存原图。强度越高，变化通常越大。每轮边长 256–4096、16 对齐，总像素不超过 4,194,304。
- **模型选择**可切换兼容权重，显存紧张选 `min_memory`。实测为默认 SFT INT8 / high。画质预设分别为 10、25、36 步。可选串联 LoRA；图像输入三选一：图生图、局部重绘（同尺寸遮罩，白色重绘）、参考图编辑。每次接一张 RGB 图。结构控制为实验功能，需在 `models/controlnet` 提供匹配的 MOSS 适配器，未用真实控制权重验收，不能直接拿普通 ControlNet 代替。
- 模块传递**配置**而不是 PyTorch `MODEL` 或 `LATENT`，采样和 VAE 解码在 C++ 引擎内完成。`info` 包含实际输出尺寸和 `timings_s` 分阶段耗时。旧版 `MossBridgeGenerate` 与 01–04 工作流保留。升级后重启后端、刷新网页，勿重复安装。离线测试：在插件目录运行 `python -m unittest discover -s tests`。

## 安装

1. 在 ComfyUI 根目录运行下方命令，或把 Release 压缩包解压到 `custom_nodes`。用过开发版 `ComfyUI-MossBridge` 的用户只保留一份，避免重复注册。无需另外安装 Python 依赖。

   ```sh
   git clone https://github.com/Loong-OvO/ComfyUI-MOSS-Image-CPP.git custom_nodes/ComfyUI-MOSS-Image-CPP
   ```

2. 下载对应系统和显卡驱动的 [MossInfer 2.4.0](https://github.com/AIGCPP/mossimage.cpp/releases/tag/v2.4.0)，保留完整动态库目录。在启动 ComfyUI 的同一个终端设置路径，或将引擎的 `bin` 加入 PATH。systemd 用户请在服务环境里设置。

   ```bash
   export MOSS_SERVER_PATH=/opt/mossinfer/bin/moss-server
   ```
   ```powershell
   $env:MOSS_SERVER_PATH='D:\MossInfer\bin\moss-server.exe'
   ```
3. 从 [Comfy-Org](https://huggingface.co/Comfy-Org/MOSS-Image/tree/main) 下载下列文件放入实际模型根目录。已有同名权重可复用，编辑 LoRA 仅在参考图编辑时需要。全套约 13.30 GB。

```
diffusion_models/moss_image_sft_int8_convrot.safetensors
text_encoders/qwen3.5_9b_w4a8_gptq.safetensors
vae/flux2-vae_small.safetensors
loras/moss_image_edit_lora_rank_64_bf16.safetensors  # editing only
mossinfer/sft/                                      # bundle metadata and tokenizer
```

4. 在 ComfyUI 根目录运行以下命令。脚本只从魔搭下载配置和分词器，校验 SHA-256，不覆盖冲突文件。外置模型盘请把末尾路径改成对应的绝对路径。

   ```sh
   python custom_nodes/ComfyUI-MOSS-Image-CPP/tools/prepare_moss_bundle.py models/mossinfer/sft
   ```
5. 重启 ComfyUI，搜索 `MossBridgeGenerate`，或把 `example_workflows` 中的 JSON 拖到画布。01 改提示词，02 拖动布局框，03 生成海滨全景，04 需先选本地图片。分区排版依赖新版 ComfyUI 自带的布局节点。



- 纯文生图输入提示词；布局工作流可拖动文本或物体框；接入一张参考图时自动启用编辑 LoRA，将提示词改为编辑指令。输出宽高为 16 的倍数。节点只接受图像张量，不接受工作流指定可执行文件、输出路径或任意 LoRA 路径。
- 保温 `keep_alive` 默认 0：每次释放引擎。连续试稿可设 60 秒并改变种子；同样输入可能被 ComfyUI 缓存。切回原生工作流前用 0 跑最后一张或等计时结束。退出或取消时关闭子进程。该节点会卸载同一 ComfyUI 实例缓存的 PyTorch 模型，不建议同时跑其他大模型。
- 固定 high / balanced、er_sde / simple。相同 seed 仅用于构图对照；不同推理内核、随机数与引导行为不保证像素一致。单卡，继承 CUDA_VISIBLE_DEVICES。
- 仅使用可信的本地模型。不要将未认证的 ComfyUI 直接暴露到公网。模型与引擎按各自许可证使用。
## 提示缺少 `MossBridgeGenerate` 怎么办？

**安装后要重启 ComfyUI 后端，单独刷新网页不会加载新节点。** 先保存画布，等队列清空后重启 ComfyUI，再刷新网页、重新打开工作流。

- 在 ComfyUI 地址后加上 `/api/object_info/MossBridgeGenerate`。如果返回内容包含 `MossBridgeGenerate`，节点已注册。旧标签页仍显示占位框时，强制刷新并重新打开 JSON。
- 如果返回 `{}`，检查启动日志中的导入错误，确认已启用自定义节点，且 `__init__.py` 直接位于 `custom_nodes/ComfyUI-MOSS-Image-CPP/` 下，没有重复嵌套文件夹。
- 能看到节点但运行失败时，再检查 `MOSS_SERVER_PATH`、配置目录和权重。C++ 引擎在运行时才启动，缺少引擎和缺少节点是两个不同问题。

### 正反提示词在哪里？

示例 01 中，上方是正向提示词，下方是反向提示词，都支持多行输入。示例 02 的正向输入已连接排版节点，请在上游修改场景描述；反向提示词仍在本节点填写。

![MossBridge 正反提示词多行输入框实拍](docs/mossbridge-node.png)

## 实测与授权

RTX 3080，1024 × 1024 海报，25 步，CFG 2.5。一次完整执行冷启动 20.28 秒、复用引擎换种子 17.02 秒，另一次原版工作流为 23.57 秒。不同后端的引导和采样细节有差别，不代表固定提速或画质等价。

本插件使用 [MIT](LICENSE)。不附带权重或推理引擎。上游项目及模板来源见 [英文说明](README.md#license--credits)。