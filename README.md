# oMLX for M4 Max

在 **M4 Max 36 GB** 上运行 **Qwen4-35B-A3B oQ4e-MTP**。这份个人 fork 面向单用户的长思考、工具调用、代码生成和图文分析。高性能档按 macOS 电源模式选择 Lightning MTP 或 DFlash2，低内存档给其他应用留出更多统一内存。两档共用一份主干，PLE 表从 SSD 映射。

[安装](#安装) · [启动与切换](#启动与切换) · [连接客户端](#连接客户端) · [实测与取舍](docs/m4max.md) · [上游 oMLX](https://github.com/jundot/omlx)

## 选哪一档

| 使用场景 | 命令 | 推理配置 |
| --- | --- | --- |
| 日常使用 | `./start.command` | 高性能，启动时自动选头 |
| 同时运行 Xcode、DeskBrief 等应用 | `./start.command --mode memory` | 原生 MTP，主干与草稿的 41 层共用 128 个专家槽 |
| 只有主干权重，或希望固定原生头 | `./start.command --head mtp` | 高性能，原生 MTP，最大深度 7 |
| 固定外置草稿 | `./start.command --head dflash2` | 高性能，8 行验证块，草稿在加载时量化为 4 位、分组 64 |

**自动选头**读取一次 `pmset -g`。低电量用 MTP，高能耗用 DFlash2。系统设为自动或状态不明时用 MTP。切换电源模式后重启服务即可重新选择。启动器不改变系统电源、风扇或换页设置。

高性能常驻路由专家，预填充时由 CPU、GPU 和单 ANE 协作，热前缀上限 3 GiB。低内存按需读取专家，MTP 最大深度 4，使用 GPU 预填充、256 MiB 热前缀和 3 GiB 临时 SSD 前缀缓存。它通常更慢，完成同一任务也可能消耗更多焦耳。

## 安装

使用 Apple Silicon 原生终端、Python 3.11–3.13、完整 Xcode 和 Metal 工具链。本机验证环境为 Python 3.13、MLX 0.32.5、nanobind 3.1.0。请使用这个仓库的源码和原生内核。上游的 Homebrew 包与 DMG 不包含这里的优化。

```sh
git clone -b m4max https://github.com/iBobbyTS/omlx.git
cd omlx
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
xcrun -sdk macosx metal --version
make install PYTHON="$PWD/.venv/bin/python"
```

等待 `All native custom kernels are available.`。更新内核源码或更换 Python 环境后，重新运行 `make kernels PYTHON="$PWD/.venv/bin/python"`。

### 准备权重

权重由各自的模型仓库分发。若已有相同修订，直接用下方路径参数或符号链接复用。新安装在仓库根目录下载[主干](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/b2ba2a33a33b9885ec2795ad418bcf54735499d1)和可选的 [DFlash2 草稿](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c57d1bbcaafd9d1f76926faeec721d46328d4272)。

```sh
.venv/bin/hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --revision b2ba2a33a33b9885ec2795ad418bcf54735499d1 \
  --local-dir .m4max/Qwen4-35B-A3B-oQ4e-mtp
.venv/bin/hf download incoai/Qwen4-35B-A3B-DFlash2 config.json model.safetensors \
  --revision c57d1bbcaafd9d1f76926faeec721d46328d4272 \
  --local-dir .m4max/Qwen4-35B-A3B-DFlash2
```

原生 MTP 和低内存只需要主干。Qwen4 分词和图像预处理需要执行模型附带的 Python 代码，请只用可信目录。启动器按[固定清单](m4max/checkpoints.json)校验代码、配置、分片大小和所选外置草稿。首次安装建议完整检查主干 SHA-256，会顺序读取约 35 GB。

```sh
./start.command --head mtp --check --verify-weights
./start.command --head dflash2 --check
```

## 启动与切换

在终端运行 `./start.command`，也可以在 Finder 双击 [start.command](start.command)。模型在首次请求时加载。首个长提示可能还需编译 ANE 程序，首张图片会加载视觉权重。需要指定现有模型路径或更换端口时，传入包含 `config.json` 的目录。

```sh
./start.command --model "/path/to/Qwen4-35B-A3B-oQ4e-mtp" \
  --draft "/path/to/Qwen4-35B-A3B-DFlash2" --port 8001
```

- 加 `--check` 只检查选头与文件，不启动服务。自动选中 DFlash2 时如缺少草稿，补齐文件或指定 `--head mtp`。低内存与 DFlash2 不能组合。
- 按 **Ctrl+C** 等待卸载后再切换。每个检出目录只允许一个专用服务，并发上限为 1。其他程序或另一份检出仍能加载同一模型，请避免重复启动。
- 专用入口使用独立临时配置，关闭 oMLX 内存预检，由 macOS 管理内存压力。低内存的前缀可能含对话信息，正常退出清理 `.m4max/session-*`，异常终止可能残留。高性能模式的前缀仅存内存。
- 通用服务器仍可用 `.venv/bin/omlx serve --model-dir ~/models --model-profile MODEL=PROFILE` 临时选择已保存的 Profile。填物理模型 ID 和 Profile 内部名称，每个模型可指定一次。显式请求已公开的 Profile 优先。此命令使用常规 oMLX 设置，M4 Max 自动选头由专用入口提供。

## 连接客户端

默认地址为 `http://127.0.0.1:8000/v1`，模型 ID 为 `Qwen4-35B-A3B-oQ4e-mtp`。仅监听本机，默认无密钥。其他本机进程也可以访问该端口。专用入口不允许跨域网页访问，客户端可使用 OpenAI Chat Completions 协议。

```sh
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-oQ4e-mtp","messages":[{"role":"user","content":"用 Python 实现一个保序去重函数。"}],"temperature":0,"top_p":1,"chat_template_kwargs":{"enable_thinking":false},"max_tokens":300}'
```

**DeskBrief** 在截图分析和工作内容总结的模型设置中分别选 `oMLX (M4 Max)`。预设使用默认端口且不带密钥。先启动服务，再做连接测试。截图可选择多模态或本机 OCR。若设置了 `OMLX_API_KEY` 或使用非默认端口，改用手动配置的 OpenAI 兼容客户端。

**长思考和工具调用**建议使用 `temperature: 0`、`top_p: 1`，可触发高性能专用的贪心验证路径。长任务打开 `enable_thinking` 并给思考和最终答案留足总输出预算。通过日志中的 `Qwen4 policy` 查看实际草稿，极短回答可能在第一个验证窗口前结束。

## 实测与边界

以下是 M4 Max 32 核 GPU、36 GB、单流、温度 0 的历史同题结果。每轮共 32,768 个输出 token，涵盖固定 8K 思考、16 轮工具流程和综合代码。端到端速度包括工具执行与等待。各档分别比较，两轮取均值。

| macOS 模式 | 原生 MTP | DFlash2 | 双驻留研究版 |
| --- | ---: | ---: | ---: |
| 低电量 | **72.77 tok/s** | 71.71 tok/s | 72.16 tok/s |
| 高能耗 | 145.89 tok/s | **154.22 tok/s** | 151.47 tok/s |

低电量原生 MTP 在这批任务中比 DFlash2 早约 6.7 秒完成，少用约 309 J。高能耗以速度优先。早期 337 项对照中低内存把进程物理峰值从 27.67 GiB 降到 6.12 GiB，整批耗时从 1,522 秒增加到 2,146 秒。当前合并版只做了短请求实测，表中数字来自此前的引擎快照。其他芯片、并发、持续热负载和随机采样尚无同条件结论。ANE 使用私有运行时，系统升级后需复验。

[优化报告、失败方案和证据边界](docs/m4max.md) · [长任务交互对照](docs/m4max-decode.html) · [内存交互对照](docs/m4max-memory.html)

## 来源与许可

基于 [jundot/omlx v0.8.5](https://github.com/jundot/omlx/tree/318f6c65e1ba74772233e67b0c0e1b094f5ba96c)，沿用 [Apache 2.0](LICENSE)。独立维护 `m4max` 分支，保留上游版权和许可证。上游通用服务的说明见[原版文档](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/README.md)。模型及各依赖遵循各自的许可。
