# Tela MiniMax-H3 Studio Fork (`er_sde` + Native FP16 VAE + Two-Pass + Zero-Dep WebUI)

> **开源协议与上游声明 / Upstream & License Notice**  
> 本项目是基于上游项目 **[sfumato-ai/tela](https://github.com/sfumato-ai/tela)**（`v0.4.34`）的社区衍生魔改版本，**完整保留并严格遵循上游的 [Sfumato Source-Available Community License v1.0](LICENSE)**（个人/学术/年营收与融资均低于 100 万美元的实体可免费使用、修改与分发；商业超阈使用须联系上游获取商业授权）。所有修改文件均在文末明确列出。  
> 本衍生版的 C++ 引擎魔改（`er_sde` 移植、原生 FP16 Video VAE 解码、多视频/多音频参考）、零依赖 WebUI 及测试文档由 **Neon** 协助完成。

---

## 一、为什么 Tela 架构被严重低估？（项目用处与核心优势）

目前社区对上游 [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) 的普遍印象还停留在“**更省显存、更吃内存**”，但真正颠覆性的地方在于它**极致的推理吞吐速度**——可以反过来用速度去**硬堆起手像素量**，抹平高分辨率采样的耗时劣势，实现**分辨率反超的同时总耗时反而更短**：

- **告别传统 ComfyUI 的低分硬拉**：在 ComfyUI 里跑高动态打斗视频，往往被迫从 `960×544` 起手再接 `1.6×` 这样夸张的放大倍率，不仅低采样率伪影明显，高倍放大还容易糊；单在 ComfyUI 上跑 `1280p` 的 10 秒视频耗时都远超 1000 秒。
- **近 1 MP 起手 + `1.4×` 低倍精修**：借助 Tela 的 C++20/CUDA 极速流式架构，**一采（Pass 1）直接用接近 `1 MP`（`1280×736 ≈ 0.94 MP`）起手，二采（Pass 2）只需 `1.4×` 较低倍率精修到 `1792×1024`**，大幅减少放大模糊与动态伪影。
- **接近 LTX 的效率、碾压 LTX 的画质**：在 **12 GB 显存（RTX 4070 SUPER）+ 32 GB 内存（配合适量虚拟内存）** 下，配合精确噪声步分配 + 蒸馏 Turbo LoRA：
  - `euler + int8 Video VAE` 仅需 **~959 秒** 跑完完整 `1792×1024` 10 秒（241 帧）二采成片；
  - 换用 **`er_sde + 原生 fp16 Video VAE`** 涨至 **~1133 秒**（约 18–19 分钟），换来画质明显跃升与高速形变大幅减少。
  - 12G + 32G 在 **~1000 秒量级硬出 1080p 级 10 秒视频**，效率已经逼近 LTX 架构，而画面质感、物理动态与人物一致性远非 LTX 可比。

当然，原版 `tela` 目前仍处于非常原始的早期阶段——**没有前端 WebUI，属于“要什么没什么，但真的快”**。因此本衍生版同时改造了 **C++/CUDA 底层引擎** 与 **零依赖本地 WebUI**，把原版在画质、多模态与易用性上的短板一次性补齐：
1. **缺少 `er_sde` 采样器**：原版只有 `lcm / euler / piflow`，在高动态打斗/高速运动场景下 `euler` 容易出现结构拖影或兵器变形；
2. **缺少原生 FP16 Video VAE 解码**：原版主打 `int8 / int4` Video VAE 解码，细节偏糊、暗部容易发灰出现量化块；
3. **缺少 ComfyUI 级多视频/多音频参考控制**：原版 `--ref` 单次渲染仅支持 1 条引导视频 + 1 条音频，且会自动抓取参考视频音轨；
4. **缺少开箱即用的二采管线与前端**：命令行手拼长参数、噪声步（`--knots`）与二采流程门槛较高。

本衍生项目同时改造了 **C++/CUDA 底层引擎** 与 **零依赖本地 WebUI**：

| 模块 | 新增 / 改造内容 |
| :--- | :--- |
| **C++ 采样器** | 移植 ComfyUI **`CONST er_sde`** 采样器（`--sampler er_sde`），兼容单窗与长视频多窗（MultiDiffusion） |
| **C++ Video VAE** | 新增原生 **`FP16` Video VAE 解码路径**（`--quant vae-video-dec=fp16`），12 GB 显存可稳跑 10s `1792×1024` 二采 |
| **C++ 多模态参考** | 原生对齐 ComfyUI `MiniMaxH3ReferenceToVideo`：支持最多 **9 张图**（`--ref`）+ **3 条参考视频**（`--ref-video path[:mp][:audio\|mute]`，默认静音、每条独立开关是否参考原音频）+ **3 条独立音频**（`--ref-audio path`） |
| **噪声步方案** | 内置验证过的 `beta + H3SigmaRefiner` 噪声步（S1 9步最优 / S3 8步快速 / 旧基线 7步 / 自由步数 / 自定义 `--knots`） |
| **一键二采管线** | Pass 1 → **1.4× Lanczos 像素空间放大** → Pass 2 `--canvas` 4步低去噪精修（`d=0.35`，`>141f` 自动开启 `--window-frames 141` 滑窗，Pass 2 可勾选自动丢弃参考视频防 12 GB OOM） |
| **零依赖 WebUI** | 单文件 `webui/server.py` + `webui/index.html`（仅需 Python 标准库 + `Pillow`，无需安装 ComfyUI），含在线音视频裁切/调帧率、32对齐 `MAX`/`MATCH`、常用素材库（纯 ASCII 磁盘路径防 Windows 乱码 + 前端自由中文改名）、成片画廊与同名 `.txt` 参数侧车 |

> [!NOTE]
> **关于二采放大方案的说明**：本项目目前的二采流程采用的是 **FFmpeg 像素空间 Lanczos 放大（`scale=W:H:flags=lanczos`）+ Pass 2 `--canvas` 低去噪重绘（`d=0.35`）**，**目前尚未实现潜空间放大（Latent Upscale）**。实测在 12 GB 显存上这套 Lanczos + Pass 2 重绘方案稳定无 OOM，细节与锐度提升明显。

---

## 二、实测环境与实际成果（含精确耗时）

### 测试硬件与软件环境
- **GPU**：NVIDIA GeForce RTX 4070 SUPER（12 GB VRAM，`sm_89`）
- **RAM**：32 GB 系统内存 + 适量 Windows 虚拟内存（`TELA_VRAM_BUDGET=10gb`）
- **OS / 工具链**：Windows 11 + CUDA 12.8.1 + MSVC 2022 + CMake 3.31 + Ninja
- **测试底模**：`Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`
- **文本编码器**：`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（`embed_tokens=BF16`）

> **预编译包说明**：本仓库 GitHub Releases 提供 Windows 预编译包（`tela.exe` + `h3.dll`，基于 **CUDA 12.8 / RTX 40 系 `sm_89`** 编译），RTX 40 系用户可直接下载解压到 `bin/` 搭配 `webui/start_webui.bat` 使用；RTX 30 系（`sm_86`）或 50 系（`sm_120`）请按下方第四节自行编译。

### 实测案例：10 秒（241 帧）双人高动态打斗二采单变量 A/B 对比
- **分辨率路径**：Pass 1 `1280×736`（241 帧，10.0s，S1 9步，`--spark on`，`--shift 12/3`）→ 1.4× Lanczos → Pass 2 `1792×1024`（241 帧，`--window-frames 141`，4步 `d=0.35`）
- **参考图**：2 张人像参考图（ComfyUI `MAX` 32对齐 `672×1024`）
- **LoRA 栈**：`minimax_h3_turbo_v4_step600_ema_pruned_comfyui:1.0` + `H3_Combat_V2:0.7` + `Motion_Repair_V2:0.5(P1)/0.3(P2)` + `H3_speed_slider_1.1:3.0`
- **固定 Seed**：`42` | **显存溢出（OOM）**：`0 次`

| 对比组 | 采样器 + Video VAE | Pass 1 耗时 | Pass 2 耗时 | **总耗时（含放大）** | 实测画质与动态结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **对照组 A** | `euler` + `int8 VAE` | `419.2 s` | `531.6 s` | **`958.7 s`（15m 59s）** | 10 秒全程稳定不崩，但高速挥刀/法杖存在轻微结构模糊，暗部绒布质感略发灰 |
| **实验组 B ⭐** | **`er_sde` + 原生 `fp16 VAE`** | `460.5 s` | `663.7 s` | **`1132.6 s`（18m 53s）** | DiT 采样阶段本身略快于对照组；多出的 `173.9 s` 来自原生 FP16 VAE 编解码，换来高速兵器完整度、暗部绒布纹理、发丝与飞溅火花锐度的肉眼级提升 |

### 实测案例 2：多模态原生引擎验证（2 图 + 2 视频 + 1 独立音频）
- 同时挂载 2 张参考图 + 2 条参考视频（`<Video 1>` 开启 `:audio`、`<Video 2>` 设为 `:mute`）+ 1 条独立 `.wav` 参考音频，通过 `--sampler er_sde` + `--quant vae-video-dec=fp16` 在 RTX 4070 SUPER 上单次端到端渲染通过（`exit=0`，Qwen3-VL / Video VAE / Audio VAE / DiT 打包与解码全链路正常）。

---

## 三、测试视频展示与完整复现提示词

> **仓库瘦身说明**：本地 `.mp4` 成片文件已加入 `.gitignore`，**不会随代码仓库打包上传**。  
> 发布者可在 GitHub 网页端编辑本 `README.md` 时，直接将本地两个测试成片（`A_euler_int8_pass2_1792x1024.mp4`、`B_ersde_fp16_pass2_1792x1024.mp4`）拖拽粘贴到下方占位区，GitHub 会自动托管并渲染为可在线播放的视频卡片。

### 测试视频（10 秒 `1792×1024` 二采 A/B 对比）

- **对照组 A（`euler + int8 VAE`，总耗时 `958.7 s`）**：

https://github.com/user-attachments/assets/6d02d2e9-96d0-4da3-ad71-26f984f8087f

- **实验组 B（`er_sde + 原生 fp16 VAE`，总耗时 `1132.6 s`）**：

https://github.com/user-attachments/assets/55b91779-350d-4d8c-b83f-6168df5819c4

<details>
<summary>点击展开：上述 10 秒测试视频使用的完整 6 段结构化 H3 Ref2VA 提示词与核心参数</summary>

#### 核心参数
- **Pass 1 Knots（S1 9步）**：`1.0,0.993665,0.977398,0.947077,0.889464,0.769049,0.656424,0.384524,0.112625,0.0`
- **Pass 2 Knots（4步 `d=0.35`）**：`0.8466,0.7523,0.5873,0.3032,0.0`
- **CFG / Shift / Seed / Audio**：`1.0` / `12/3` / `42` / `generate`
- **Pass 1 → Pass 2**：`1280×736 (241f)` → Lanczos `1.4×` → `1792×1024 (241f, --window-frames 141)`

#### 完整 Prompt
```text
subject_definitions:
<Subject 1>: The short silver-white bob-haired woman from <Picture 1>, wearing a black headband, a black cloth blindfold covering her eyes, a black velvet high-collar gothic dress with a chest keyhole cutout, puffed sleeves with black feathery cuffs, high thigh slits, black thigh-high stockings, white-and-black gloves, holding her dark-wrapped steel katana sword.
<Subject 2>: The silver-white twin-tailed elf mage woman from <Picture 2>, with pointed elf ears and red dangling earrings, wearing a white-and-gold trimmed cape and mage robe over a black-and-white striped shirt with a black belt, holding her red-and-gold crescent staff with a crimson red orb and red ribbon.

summary:
[reference generation] High-energy live-action cinematic martial arts duel inside a sunlit abandoned ruined industrial steel factory where <Subject 1> and <Subject 2> clash dynamically with katana and staff amidst bright metal sparks and swirling sunlit dust.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, pale skin, red lips, short silver-white bob hair, black headband, black blindfold, black velvet gothic dress with feathery cuffs, thigh-high stockings, white-and-black gloves, and steel katana sword fully_preserved from <Picture 1>.
<Subject 2> (throughout [Shot 1]): face, identity, long silver-white twin-tail hair, pointed elf ears, red drop earrings, white-and-gold trimmed cape and robe, striped shirt, black belt, and red-orb crescent staff fully_preserved from <Picture 2>.

detailed_description:
[Shot 1] Live-action cinematic 35mm wide-to-medium tracking shot inside a vast sunlit abandoned industrial factory with rusted steel pillars, debris-strewn concrete floor, and warm golden sunbeams cutting through tall broken windows. At the start, <Subject 1> sprints forward from the left across the dusty floor, lunging low and whipping her steel katana in a lightning-fast horizontal slash toward <Subject 2>. <Subject 2> plants her boots firmly on the right, gripping her red-and-gold crescent staff with both hands to parry the katana blade head-on, triggering a crisp burst of bright golden sparks at the impact point as dust billows from their feet. <Subject 1> immediately pivots into a tight acrobatic spin, her black velvet skirt and silver bob hair flying sharply, launching a rapid high diagonal follow-up slash and a swift low sweeping kick. <Subject 2> vaults backward agilely to evade the sweep, her white-and-gold cape and silver twin-tails billowing through shafts of sunlight, then steps back in and swings her staff in a forceful counter-arc that pushes <Subject 1> skidding across the concrete in a spray of fine dust before both rush back together and lock katana against staff in a tense close-range standoff, sparks crackling between the weapons. The camera orbits and tracks smoothly at eye-to-waist level with natural handheld momentum, crisp sharp focus on both cosplayers' faces, costumes, and weapons, realistic fabric motion and physical footwork.

overall_soundscape:
Sharp metallic katana whooshes slicing the air, crisp clanging steel-on-staff weapon clashes with bright spark crackles, rapid boots stomping and skidding on gritty concrete, rustling velvet and cape fabric, vast echoing abandoned factory ambience.

non_diegetic_music:
None.
```
</details>

---

## 四、快速部署与从源码编译（AI 一键部署友好）

### 1. 环境前置依赖（Windows）
- **编译环境**（若直接用 Release 预编译二进制可跳过）：Visual Studio 2022（C++ 桌面开发）+ CUDA Toolkit 12.8+ + CMake 3.28+ + Ninja
- **运行环境**：Python 3.10+ + `pip install pillow` + `ffmpeg` / `ffprobe`（放入 `bin/` 或系统 `PATH`）

### 2. 从源码编译 `tela.exe` 与 `h3.dll`
在 **x64 Native Tools Command Prompt for VS 2022** 中执行（按你的显卡架构调整 `CMAKE_CUDA_ARCHITECTURES`：RTX 30 系=`86`，40 系=`89`，50 系=`120`）：

```bat
set VSLANG=1033
cmake -S native -B build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_C_COMPILER=cl ^
  -DCMAKE_CXX_COMPILER=cl ^
  -DCMAKE_CUDA_ARCHITECTURES=89 ^
  -DH3_TESTS=OFF
cmake --build build --parallel
```

> **Windows 中文系统编译提示**：如果修改头文件后做增量编译，建议清理 `build/CMakeFiles/h3_engine_obj.dir` 与 `build/CMakeFiles/h3_engine.dir` 后重编，避免 MSVC 中文依赖输出导致 Ninja 漏编头依赖。

### 3. 准备模型目录（可直接复用 ComfyUI 模型目录）
设置环境变量 `TELA_MODELS` 指向包含以下子目录的模型根目录（或将模型/目录软链放到本仓库根目录下的 `models/`）：
```text
models/
├── diffusion_models/   # MiniMax-H3 剪枝版 DiT 权重（如 Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors）
├── text_encoders/      # qwen3vl_32b_minimax_h3_int8_convrot.safetensors（embed_tokens 须为 BF16）+ qwen2-tokenizer/
├── vae/                # minimax_h3_video_vae_fp16.safetensors, minimax_h3_audio_vae_fp32.safetensors
└── loras/              # Turbo / Combat / Motion_Repair / speed_slider 等 LoRA
```

> [!IMPORTANT]
> **⚠️ 文本编码器（Qwen3-VL-32B）必看避坑：不支持直接加载 ComfyUI 的 FP8 权重！**  
> `tela` 原生 Qwen3-VL 加载器（`native/src/models/qwen3vl/qwen3vl.cpp`）**不直接支持 FP8（`float8_e4m3fn`）格式的文本编码器**，且 `model.embed_tokens.weight` 仅支持 **`BF16`**（或带行缩放的 `INT8`）。
> - **推荐做法**：直接使用 `tela` 兼容的 `INT8`（`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`）、`INT4` / `NVFP4` 或完整 `BF16` 文本编码器。
> - **如果你使用的是社区魔改 / 去审查版 FP8 权重**（或仅 `embed_tokens` 为 FP8 的权重）：必须先用下面脚本把 FP8 张量按对应 `scale` 反量化还原回 **`BF16` / `FP16`**（`tela` 内部统一按 `BF16` 读取非量化权重），否则运行时会直接报错退出：
>
> ```python
> # 将含 FP8 张量（含 model.embed_tokens.weight）的 Qwen3-VL safetensors 反量化还原为 BF16
> import torch
> from safetensors.torch import load_file, save_file
>
> src = "qwen3vl_32b_fp8_input.safetensors"
> dst = "qwen3vl_32b_minimax_h3_bf16.safetensors"
>
> sd = load_file(src, device="cpu")
> out = {}
> for k, v in sd.items():
>     if k.endswith(".weight_scale") or k.endswith(".scale_weight"):
>         continue
>     if v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
>         scale_key = k.replace(".weight", ".weight_scale")
>         if scale_key not in sd:
>             scale_key = k.replace(".weight", ".scale_weight")
>         w = v.to(torch.float32)
>         if scale_key in sd:
>             w = w * sd[scale_key].to(torch.float32)
>         out[k] = w.to(torch.bfloat16)
>     elif k == "model.embed_tokens.weight" and v.dtype != torch.bfloat16:
>         out[k] = v.to(torch.bfloat16)
>     else:
>         out[k] = v
> save_file(out, dst)
> print("Done ->", dst)
> ```
>
> *(若你用的是 `int8_convrot` 权重但 `model.embed_tokens.weight` 为 FP8/FP16，只需把该单一张量转为 `torch.bfloat16` 即可保持其余 INT8 权重不变，大幅节省内存。)*

### 4. 一键启动 WebUI
```bat
set TELA_MODELS=D:\path\to\your\ComfyUI\models
webui\start_webui.bat
```
或直接运行 `python webui/server.py`（自动探测 `bin/` 或 `build/` 下的 `tela.exe`），浏览器访问 `http://127.0.0.1:7860`。

可选环境变量：
- `TELA_ROOT`：项目根目录（默认自动取 `webui/` 上级目录）
- `TELA_BIN`：`tela.exe` 所在目录（默认自动探测 `bin/` 与 `build/`）
- `TELA_MODELS`：模型根目录
- `TELA_OUTPUT`：成片输出目录（默认 `<TELA_ROOT>/output`）
- `TELA_WEBUI_PORT`：WebUI 端口（默认 `7860`）

---

## 五、CLI 新增参数速查

```bash
# 1) er_sde + 原生 FP16 Video VAE 解码
tela render --sampler er_sde --quant vae-video-dec=fp16 --quant vae-video-enc=fp16 ...

# 2) ComfyUI 对齐多模态参考（最多 9 图 + 3 视频[独立勾选是否参考音频] + 3 独立音频）
tela render \
  --ref char1.png:672x1024 \
  --ref char2.png:672x1024 \
  --ref-video motion1.mp4:0.5mp:audio \
  --ref-video motion2.mp4:0.5mp:mute \
  --ref-audio voice_ref.wav \
  --audio generate \
  --prompt "使用 <Picture 1> <Picture 2> <Video 1> <Audio 1> <Video 2> <Audio 2> ..." \
  -o out.mp4
```

---

## 六、相对上游 `sfumato-ai/tela` 的修改文件清单

为遵循 [LICENSE](LICENSE) 第 4(b) 条规定，以下列出本衍生版相对上游修改与新增的全部源码文件：

- **移植 `CONST er_sde` 采样器**：
  - `native/src/models/common/sampler.h`, `native/src/models/common/sampler.cu`
  - `native/src/models/h3/dit.h`, `native/src/models/h3/dit_sampler.h`, `native/src/models/h3/dit_sampler.cpp`, `native/src/models/h3/dit_windowed.cpp`
- **原生 FP16 Video VAE 解码支持**：
  - `native/src/models/h3/video_vae.h`, `native/src/models/h3/video_vae.cpp`
  - `native/src/models/h3/kernels/video_vae_kernels.h`, `native/src/models/h3/kernels/video_vae_patch.cu`, `native/src/models/h3/kernels/video_vae_quant.cu`
- **原生多视频（最多 3 条 + 独立音频开关）与多独立音频（最多 3 条）参考支持**：
  - `native/apps/h3/main.cpp`
  - `native/src/engine/options.h`, `native/src/engine/options.cpp`, `native/src/engine/stages.h`, `native/src/engine/codecs.cpp`, `native/src/engine/pack.cpp`, `native/src/engine/engine_internal.h`, `native/src/engine/engine.cpp`
  - `native/src/models/qwen3vl/qwen3vl.h`, `native/src/models/qwen3vl/qwen3vl_tokens.cpp`, `native/src/models/qwen3vl/qwen3vl.cpp`
- **新增零依赖多模态 WebUI**：
  - `webui/server.py`, `webui/index.html`, `webui/start_webui.bat`
