# Qwen3-TTS Native Windows（Triton + CUDA Graph）

在 **Windows 11 原生环境**里加速 **Qwen3-TTS 1.7B VoiceDesign**，不需要 WSL2。

通过 CUDA Graph 解码捕获和 Triton kernel fusion 加速，提供 OpenAI 兼容的 TTS 接口，并保留 12 个示例声线。可直接接入 [LunaTranslator](https://github.com/HIllya51/LunaTranslator) 的“大模型通用接口”（[官方文档](https://docs.lunatranslator.org/zh/README.html)）。

> The upstream `qwen3-tts-triton` project was only verified on Linux/WSL2. This repository shows that the same CUDA Graph + Triton combination works on **native Windows 11**, with pinned versions and a tested setup.

## 目录

- [实测结果](#实测结果)
- [特性](#特性)
- [环境要求](#环境要求)
- [安装](#安装)
  - [手动下载模型](#手动下载模型)
- [LunaTranslator 配置](#lunatranslator-配置)
  - [用 Web UI 自动配置 Luna](#用-web-ui-自动配置-luna)
  - [服务端接口](#服务端接口)
  - [流式输出](#流式输出)
- [参数说明](#参数说明)
- [声音配置](#声音配置)
  - [可选：用 Base 模型固定角色音色](#可选用-base-模型固定角色音色)
- [声线管理 Web UI](#声线管理-web-ui)
- [限制与说明](#限制与说明)
- [排障](#排障)
- [致谢与许可](#致谢与许可)
- [English summary](#english-summary)

## 实测结果

测试环境：Windows 11、RTX 5090 D（32 GB）、Python 3.12、`torch 2.9.1+cu128`、Triton 3.5.1、`qwen3-tts-triton 0.3.0`；模型为 `Qwen3-TTS-12Hz-1.7B-VoiceDesign`，低温采样。

| 后端 | 音频时长 | 生成耗时 | RTF（音频秒 / 耗时秒） |
|---|---:|---:|---:|
| 官方 `qwen-tts` 后端（旧） | 3.44 s | 8.37 s | 约 0.41 |
| 官方 `qwen-tts` 后端（旧） | 6.00 s | 14.25 s | 约 0.42 |
| **本项目（Triton + CUDA Graph）** | 3.36 s | 1.02 s | **3.28** |
| **本项目** | 3.84 s | 1.09 s | **3.53** |
| **本项目** | 2.80 s | 0.81 s | **3.44** |

通过真实 HTTP 接口（Luna 使用的 `POST /v1/audio/speech`）测试：

- 2.96 s 音频，HTTP 全程 0.91 s（RTF 3.26）
- 3.04 s 音频，HTTP 全程 0.90 s（RTF 3.36）

本次测试中，模型加载约 **5.1 秒**，首次 Triton 编译 + CUDA Graph 捕获约 **7.3 秒**；之后正常请求约 1 秒生成 3 秒音频。峰值显存约 **4.26 GB**。与 Basalt Qwen4（约 23 GB）同卡运行时仍正常。

> 两次旧后端的测试句长度分别为 13 字和 26 字，和新后端测试句不完全相同；这里比较的是 RTF 量级。新后端使用 12 层 Triton 融合、CUDA Graph 静态缓存；详细测试记录见 [docs/BENCHMARK.md](docs/BENCHMARK.md)。

试听（同一个“色气系少女”音色、同一句台词）：

- [新后端：Triton + CUDA Graph](docs/samples/triton-lowtemp.wav)
- [新后端：流式生成试听](docs/samples/streaming-lowtemp.wav)
- [旧后端：官方 qwen-tts](docs/samples/official-lowtemp.wav)

## 特性

- Windows 11 原生，无需 WSL2 / Docker
- Triton kernel fusion（RMSNorm、SwiGLU、M-RoPE、Norm+Residual）
- CUDA Graph 捕获 talker 与 code predictor 解码
- 真流式音频输出（chunked WAV）；LunaTranslator 客户端可边收边播
- OpenAI 兼容接口，可直接给 LunaTranslator 的“大模型通用接口”使用
- 内置声线管理 Web UI（`http://127.0.0.1:18010/ui`）：新增、编辑、删除、设为默认、试听
- Web UI 可填写 LunaTranslator 目录，一键写入 API、模型、声音列表和语速等 TTS 配置（自动备份）
- Web UI 右上角可切换流式/非流式响应，选择保存到 `settings.json` 并立即生效
- `voices.json` 保存 12 个示例声线；`instruct` 即 VoiceDesign 描述，修改后无需重启
- 支持 Luna 的语速滑块（服务端用 librosa 做 0.5～2.0 倍保持音高的时间拉伸）
- 只绑定 `127.0.0.1`，无 API Key、无外部上传

## 环境要求

- Windows 10/11 x64；本仓库在 **Windows 11** 上验证
- NVIDIA GPU，显存至少 8 GB；本项目在 **RTX 5090 D 32 GB** 上验证
- 支持 CUDA 12.8 的 NVIDIA 驱动
- 64 位 **Python 3.12**
- 约 10～12 GB 可用磁盘空间（PyTorch 约 3 GB、模型约 4.2 GB、其余依赖）

其他 NVIDIA 显卡（如 RTX 40 系）在理论上可以使用同一套 `triton-windows` + CUDA 12.8 方案，但本仓库只验证了 RTX 5090 D；若你成功，欢迎提交结果。

## 安装

1. 安装 Python 3.12（python.org，64 位）。
2. Clone 本仓库：

   ```powershell
   git clone https://github.com/302973497/qwen3-tts-native-win.git
   cd qwen3-tts-native-win
   ```

3. 运行安装脚本：

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install.ps1
   ```

   脚本会：

   - 创建 `.venv`
   - 从 PyTorch cu128 源安装 `torch 2.9.1+cu128`、`torchaudio 2.9.1+cu128`
   - 按 `requirements-win.txt` 安装固定版本依赖
   - 用 `--no-deps` 安装 `qwen3-tts-triton 0.3.0`（Windows 上由 `triton-windows` 提供 `triton` 模块）
   - 下载 `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`（约 4.2 GB）

   如果已经手动下载了模型，可以跳过下载：

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install.ps1 -SkipModelDownload
   ```

4. 启动：

   ```powershell
   .\start.bat
   ```

   首次启动会编译 Triton kernel 并捕获 CUDA Graph，约 10～15 秒；看到 `Optimized Qwen3-TTS service is running.` 后即可使用。

### 手动下载模型

Hugging Face：

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign', local_dir=r'C:\path\to\qwen3-tts-native-win\models\Qwen3-TTS-12Hz-1.7B-VoiceDesign')"
```

国内网络可在运行前设置镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

或者使用 ModelScope（先 `pip install modelscope`）：

```powershell
modelscope download Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --local-dir models\Qwen3-TTS-12Hz-1.7B-VoiceDesign
```

模型目录里自带 `speech_tokenizer`，不需要另外下载 Tokenizer。

## LunaTranslator 配置

以 [LunaTranslator](https://github.com/HIllya51/LunaTranslator) 12.1.4.10 为例：

1. 先运行 `start.bat`，确认服务地址为 `http://127.0.0.1:18010`（默认已开启流式输出）。
2. 打开 Luna 的 **语音合成 → 引擎 → 在线 → 大模型通用接口**。
3. 配置：

   - API 接口地址：`http://127.0.0.1:18010/v1`
   - API Key：留空
   - model：`qwen3-tts`
   - 支持的声音：在 `voices.json` 里的名称中用 `|` 分隔，例如  
     `姐姐|少女|姐姐-温柔|姐姐-冷艳|姐姐-强势|少女-元气|少女-软糯|少女-害羞|少女-撩人|知性女声|病娇少女|色气系少女`
   - 其他参数：留空即可

4. 在 TTS 主设置里选择声音和语速。
5. 只读译文时，打开“朗读翻译”，关闭“朗读原文”。

角色切换可在 TTS 的“语音指定”中按台词文本指定不同声音（规则匹配是静态的，不会自动识别说话人情绪）。

### 用 Web UI 自动配置 Luna

在 `http://127.0.0.1:18010/ui` 顶部的 **LunaTranslator 自动配置** 里填写安装目录，例如 `C:\FANYI\LunaTranslator`，点“检查当前配置”，确认后点“自动配置”。已在 **LunaTranslator 12.1.4.10** 的 `userconfig/config.json` 结构上验证。

它会：

- 启用 `大模型通用接口`，关闭其他 TTS 引擎
- 写入本服务地址（如 `http://127.0.0.1:18010/v1`）、空 API Key、模型 `qwen3-tts`
- 用当前 `voices.json` 更新 Luna 的支持声音列表
- 可选地保留 Luna 当前声音，或指定一个新声音
- 设置语速为 0（正常），打开“只读译文”、关闭“朗读原文”，并开启自动朗读

**Luna 必须在退出状态。** 如果检测到 LunaTranslator 进程，接口会返回 409 并拒绝写入，因为运行中的 Luna 退出时会覆盖配置。脚本会先把原配置备份为 `config.json.bak-YYYYMMDD-HHMMSS`，再原子替换 `config.json`；应用后重新启动 Luna 即可。

接口：

- `GET /api/luna/inspect?path=...`：读取当前 TTS 配置、Luna 是否运行、推荐设置
- `POST /api/luna/configure`：JSON `{"path": "...", "voice": "可选"}`，执行自动配置

### 服务端接口

- `GET /health`：服务状态、加载状态、声音列表、引擎信息
- `GET /v1/models`
- `GET /v1/audio/voices`
- `POST /v1/audio/speech` 或 `POST /audio/speech`

请求示例：

```json
{
  "model": "qwen3-tts",
  "input": "你终于来了，我等了你好久呢。",
  "voice": "色气系少女",
  "speed": 1.0
}
```

返回 24 kHz、16-bit PCM WAV。

### 流式输出

服务默认开启流式（`streaming=true`、`chunk_size=4`），`/v1/audio/speech` 会使用
`Transfer-Encoding: chunked` 返回没有固定长度的 WAV 流。LunaTranslator 的
`chatgpttts` 客户端本来就以 `stream=True` 请求，并通过 BASS 的流式接口播放，
因此不需要修改 Luna。

Web UI 右上角的 **流式传输 / 非流式传输** 开关可以实时切换并写入
`settings.json`，无需重启服务，下次启动也会保持。也可以临时用
`--stream` / `--no-stream` / `--stream-chunk-size 8` 覆盖本次启动；请求体传
`"stream": false` 仍可只关闭单次请求的流式。

实测（RTX 5090 D、低温柔性参数）：第一块音频约在 **0.20 秒**到达，而整段完整生成
原来约需 0.90 秒；代价是分块解码会让整段完成时间略长（约 1.3～1.4 秒）。流式下
`chunk_size` 越小首声越快，默认 4；可用 `--stream-chunk-size 8` 在首声与总耗时之间
取平衡。

注意：

- 流式返回使用“数据长度未知”的 WAV 头；Luna 的 BASS 播放器可以接受，但部分只支持
  普通完整 WAV 的客户端可能无法正确读取。
- `speed` 不是 1.0（例如使用 Luna 语速滑块）时会自动退回“整段生成后再时间拉伸”的
  非流式路径，避免在流中做时间拉伸。
- `chunk_size` 变小时，首声更快但分块解码开销略增。

## 参数说明

请求中可以直接传入：

- `instruct`：覆盖所选声音的 VoiceDesign 描述
- `language`：默认 `Chinese`
- `temperature`、`top_p`、`top_k`、`repetition_penalty`、`do_sample`、`max_new_tokens`
- `seed`：在生成前设置 PyTorch 随机种子
- `speed`：0.5～2.0，服务端做时间拉伸

服务端默认值：

```text
temperature=0.65, top_p=0.9, top_k=50, repetition_penalty=1.05
subtalker_temperature=0.65, subtalker_top_p=0.9, subtalker_top_k=50
```

注意：**sub-talker 采样参数在启动时写入 CUDA Graph**，所以它是服务全局设置；Luna 的“其他参数”里传 `subtalker_*` 不会在单次请求中生效。要修改，请编辑 `server.py` 的 `DEFAULT_GEN_KWARGS` 后重启服务。

## 声音配置

`voices.json` 里的每个键是一个可用的 `voice`，`instruct` 是 VoiceDesign 的风格描述：

```json
{
  "default_voice": "姐姐",
  "voices": {
    "姐姐": {
      "instruct": "成熟妩媚的成年女性声音，低沉柔滑，带一点慵懒和挑逗感，气息感明显，语速偏慢。"
    }
  }
}
```

文件在每次请求时重新读取，修改后不需要重启。示例里的 12 个声线是作者测试时的配置，可按需增删改。

VoiceDesign 是按描述生成声音，**同一角色每次生成的音色可能略有漂移**，并非固定说话人模型。

### 可选：用 Base 模型固定角色音色

如果需要固定说话人，可以用官方的 Base 1.7B 模型做 voice clone。**这不是本仓库 Web UI / 服务端的功能**，只是给需要的人一个手动入口；下面使用本仓库环境里已安装的 `qwen-tts`。

先下载 Base 权重（约 4.2 GB）：

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3-TTS-12Hz-1.7B-Base', local_dir=r'C:\path\to\qwen3-tts-native-win\models\Qwen3-TTS-12Hz-1.7B-Base')"
```

也可以用上面的 ModelScope 命令，把模型名换成 `Qwen/Qwen3-TTS-12Hz-1.7B-Base`。准备一段 3～10 秒的干净参考音频和对应的逐字文本，然后运行：

```python
from qwen_tts import Qwen3TTSModel
import torch, soundfile as sf

clone = Qwen3TTSModel.from_pretrained(
    r"models\Qwen3-TTS-12Hz-1.7B-Base",
    device_map="cuda:0",
    dtype=torch.bfloat16,
)

# 只创建一次；同一角色多句台词都复用这个 prompt，音色就固定了
prompt = clone.create_voice_clone_prompt(
    ref_audio=r"reference.wav",
    ref_text="参考音频里的完整原文",
)

wavs, sr = clone.generate_voice_clone(
    text="要朗读的台词",
    language="Chinese",
    voice_clone_prompt=prompt,
)
sf.write("cloned.wav", wavs[0], sr)
```

参考音可以是已有的干净录音，也可以先用 VoiceDesign 生成一条；`ref_text` 要与参考音频逐字对应。`x_vector_only_mode=True` 可以不提供 `ref_text`，但官方说明克隆相似度会下降。运行这段脚本时如果 18010 服务还开着，会额外加载约 4.3 GB 的 Base 权重；显存紧张时先停掉服务。完整示例见官方 [Voice Clone](https://github.com/QwenLM/Qwen3-TTS#voice-clone) 和 [Voice Design then Clone](https://github.com/QwenLM/Qwen3-TTS#voice-design-then-clone)。

## 声线管理 Web UI

服务启动后，用浏览器打开：

```text
http://127.0.0.1:18010/ui
```

![声线管理 Web UI](docs/ui.png)

页面提供：

- 左侧声线列表；右侧编辑声线名称和 VoiceDesign 描述
- 新增、保存、删除、设为默认声线
- 用当前表单里的描述直接试听，不需要先保存
- 保存后直接写入 `voices.json`，Luna 下一次请求即可使用，无需重启

所以不用再手动改 JSON 了；`voices.json` 仍然保留，方便批量编辑或备份。

相关 HTTP API：

- `GET /api/voices`：读取完整声线配置
- `POST /api/voices`：JSON `{"name": "...", "instruct": "...", "set_default": false, "original_name": "..."}`，新增、更新或重命名（`original_name` 可选）
- `DELETE /api/voices?name=...`：删除声线
- `GET /api/settings`：读取流式模式和 `stream_chunk_size`
- `POST /api/settings`：JSON `{"streaming": true|false}`（可选 `stream_chunk_size`），保存响应模式

服务会拒绝空名称、含 `|` 或换行的名称、空描述，以及删除最后一个声线；删除默认声线时会自动切换到剩余的第一个声线。流式服务的浏览器根路径 `/` 会跳转到 `/ui`，API 客户端仍可使用 `/health`、`/v1/...`。

## 限制与说明

- 本服务只实现 VoiceDesign 模式。
- 流式输出使用开放长度的 WAV 头；Luna/BASS 已验证可播，非流式 WAV 仍是完整文件。
- 当前只验证了 **Windows 11 + RTX 5090 D + Python 3.12 + CUDA 12.8**；其他平台/显卡未验证。
- 该组合依赖第三方生态：
  - `triton-windows` 是 Windows 社区支持分支，不是官方 Triton 的 Windows 发行版；
  - `qwen3-tts-triton` 的作者只验证过 Linux/WSL2；
  - 版本升级可能破坏兼容性，请保持 `requirements-win.txt` 中的版本锁定。
- 如果安装后 `import triton` 失败，请确认安装的是 `triton-windows`，而不是尝试从 PyPI 安装官方 `triton`。
- 模型权重不随仓库分发；下载和使用请遵守 Qwen3-TTS 的模型许可。

## 排障

- **`Could not infer sample rate from base model; defaulting to 24000 Hz`**：正常提示，不影响 WAV 输出。
- **`torch_dtype is deprecated`**：上游 `qwen-tts` 的提示，可忽略。
- **找不到 Python 3.12**：安装 64 位 Python 3.12，或执行  
  `powershell -ExecutionPolicy Bypass -File .\install.ps1 -Python "C:\Path\python.exe"`。
- **CUDA 显存不足**：关闭其他占用显存的程序，或使用更大的显卡；本服务本身约需 4.3 GB。
- **模型下载失败**：设置 `HF_ENDPOINT=https://hf-mirror.com`，或使用上面的 ModelScope 命令手动下载。
- **启动报端口被占用（`WinError 10013` / `WinError 10048`）**：默认端口 `18010` 被其他程序占用，或改用自定义端口后该端口落入 Windows 动态端口范围而被 Clash/代理临时占用。服务会在加载模型前直接报错并给出 `netstat` 命令；按提示执行 `netstat -ano | findstr :<端口>` 找到 PID，关闭占用程序，或换一个空闲端口并同步修改 Luna 的 API 地址。

## 致谢与许可

本仓库的胶水代码使用 MIT 许可（见 [LICENSE](LICENSE)）。感谢以下上游项目：

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) — Qwen 团队
- [qwen3-tts-triton](https://github.com/newgrit1004/qwen3-tts-triton) — Triton kernel fusion 与 Hybrid runner
- [faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) — CUDA Graph 推理
- [triton-windows](https://github.com/triton-lang/triton-windows)

同时感谢 [LunaTranslator](https://github.com/HIllya51/LunaTranslator) — 开源视觉小说翻译器，本项目 TTS 服务的目标客户端（[官方文档](https://docs.lunatranslator.org/zh/README.html)）。

更完整的第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## English summary

This repository makes **Qwen3-TTS 1.7B VoiceDesign** run fast on **native Windows 11** without WSL2. It uses CUDA Graph capture plus Triton kernel fusion, wrapped in a small OpenAI-compatible HTTP TTS server suitable for LunaTranslator. On our RTX 5090 D test machine it reached RTF 3.3–3.5, compared with RTF ~0.42 for the stock `qwen-tts` backend. The default launcher uses chunked WAV streaming; Luna's BASS player starts playback after the first chunk. A built-in web UI at `/ui` lets you manage voices without editing JSON by hand and can automatically configure LunaTranslator's TTS engine, API URL, voice list, and speech rate from its installation directory. A top-bar switch toggles streaming versus buffered responses and persists the choice in `settings.json`.

Models, Python environments, and third-party binaries are not bundled. See the Chinese sections above for installation, API, and limitations.

---

Author: [302973497](https://github.com/302973497)
