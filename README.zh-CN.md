# MOSS-Image C++ / CUDA · ComfyUI 插件

[English](README.md) · [下载 v0.1.1](https://github.com/Loong-OvO/ComfyUI-MOSS-Image-CPP/releases/tag/v0.1.1) · [四套示例](example_workflows)

在 ComfyUI 里调用 **MossInfer 的 C++ / CUDA 引擎**。Python 节点负责参数、进度和图像传递，推理由本地 `moss-server` 完成，不额外开放端口。可与原版 PyTorch 工作流共存，不需要再下载一整套模型。

已在 Linux、RTX 3080 10 GB 上通过 API 实测。Windows 已适配可执行文件路径，但尚未实机验证。仅面向 NVIDIA 单卡。这是独立社区插件。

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