# oMLX for M4 Max

在 **M4 Max 36 GB** 上运行 **Qwen4-35B-A3B oQ4e-MTP**。这份个人 fork 面向单用户的长思考、工具调用、代码生成和图文分析。高性能档按 macOS 电源模式选择 Lightning MTP 或 DFlash2，低内存档给其他应用留出更多统一内存。两档共用一份主干，PLE 表从 SSD 映射。

[安装](#安装) · [菜单栏应用](#菜单栏应用) · [模型管理](#模型管理) · [启动与切换](#启动与切换) · [连接客户端](#连接客户端) · [实测与取舍](docs/m4max.md) · [上游 oMLX](https://github.com/jundot/omlx)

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

安装完成后，可以直接用[菜单栏应用](#菜单栏应用)下载和管理模型。只使用终端的用户可跳到[命令行下载与校验](#命令行下载与校验)。

## 菜单栏应用

[Qwen4 Menu](apps/qwen4-menu) 是轻量的 SwiftUI 状态栏应用，需要 macOS 14 或更高版本、Xcode 和 Swift 6。先退出已运行的命令行服务，再从仓库根目录构建并打开应用。

```sh
apps/qwen4-menu/build.sh
open "build/Qwen4 Menu.app"
```

点击菜单栏的 **Ⓠ** 打开面板。模型齐全时，应用会自动启动本机服务，直到首个请求或手动装载才把权重读入内存。首次使用若看到「模型文件不完整」，请先按下方步骤下载。

应用通过构建时所在仓库的 `start.command` 启动服务，依赖该仓库的 `.venv` 和源码。可以移动应用，移动仓库后需重新构建。

### 日常操作

| 操作 | 效果 |
| --- | --- |
| 点击地址栏 | 复制完整地址，包含端口和 `/v1`。默认值为 `http://127.0.0.1:8000/v1`，可直接用于 DeskBrief 内置预设。 |
| 装载模型 | 提前加载权重。面板显示 oMLX 估算的模型内存，进程还会使用额外内存。 |
| 高性能 / 低内存 | 等当前推理和排队请求结束后，在原端口重启服务。等待时可取消，收起菜单仍会继续等待。重启期间短暂断开，前缀缓存清空。切换前已装载的模型会重新装载。 |
| 卸载模型 / 中断并卸载 | 立即中断当前推理并开始释放权重，回收可能需要几秒。服务继续监听，下次请求会再次装载。若已有待切换的模式，切换后保持未装载。 |
| 停止服务 | 停止监听，随后可更换模型目录或修改端口。修改端口后点「应用」，再点「启动服务」。DeskBrief 内置预设固定使用 8000。 |
| 登录时启动 | 在当前用户登录 macOS 时启动应用。若系统要求批准，点击面板中的链接前往系统设置。 |
| 退出 | 关闭应用及它启动的服务。不会接管或停止其他程序启动的服务。 |

应用记住模型目录、内存模式和端口。重新打开应用时，模型按需装载。

### 模型管理

1. 若服务在线，先点击「停止服务」。在「模型管理」输入**本地父目录的绝对路径**，或点击文件夹图标选择目录。路径自动保存，默认是仓库下的 `.m4max`。
2. 已有模型时，选择主干子目录的上一级，例如 `~/Models/Qwen4`。全新安装可选空目录。
3. 点击「下载」，应用从 Hugging Face 按[固定版本清单](m4max/checkpoints.json)补齐缺失文件。收起面板不影响下载。点击「取消」后可再次下载，已完成的文件会复用。
4. 主干通过检查后即可启动服务。两个头都齐全时，「下载」变为不可点击的「已下载」。

```text
~/Models/Qwen4/                    ← 选择这一层
├── Qwen4-35B-A3B-oQ4e-mtp/       主干和内置的原生 MTP
└── Qwen4-35B-A3B-DFlash2/        外置 DFlash2 草稿
```

原生 MTP 已包含在主干分片内，无需第三个目录。主干不完整时，推理控件禁用。下载器校验新文件的 SHA-256，保留已有文件。若提示某个文件大小或哈希不符，先将该文件移出模型目录，再点「下载」补齐。

| 主干完整时的可用权重 | 高性能 | 低内存 | 下载 |
| --- | --- | --- | --- |
| 两个头齐全 | 随电源模式选择 | 原生 MTP | 禁用 |
| 只有原生 MTP | 原生 MTP | 原生 MTP | 可补齐 |
| 只有 DFlash2 | DFlash2 | 普通解码 | 可补齐 |
| 两个头都缺 | 普通解码 | 普通解码 | 可补齐，提示速度受影响 |

在线补齐后，重启服务即可重新选头。低内存的专家卸载不支持 DFlash2。无原生 MTP 的主干需要保留固定版本的配置、分片布局和全部非 MTP 张量，索引中可省略原生 MTP 项。不要删除共享分片。补齐原生头时会在主干目录的 `.qwen4-complete` 中准备完整版本，复用校验一致的分片。不同的分片需要额外磁盘空间。

<details>
<summary>运行菜单栏应用测试</summary>

普通测试用 `swift test --package-path apps/qwen4-menu`。要复测请求中切换和卸载，先退出菜单栏及命令行服务，确认端口 18461 空闲，再执行 `QWEN4_TEST_REPOSITORY="$PWD" swift test --package-path apps/qwen4-menu`。实机测试使用仓库下的 `.m4max` 目录，需备齐两个模型子目录。

</details>

### 命令行下载与校验

权重由各自的模型仓库分发。若已有相同修订，直接用下方路径参数或符号链接复用。新安装在仓库根目录下载[主干](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/b2ba2a33a33b9885ec2795ad418bcf54735499d1)和可选的 [DFlash2 草稿](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c57d1bbcaafd9d1f76926faeec721d46328d4272)。

```sh
.venv/bin/hf download mlx-community/Qwen4-35B-A3B-oQ4e-mtp \
  --revision b2ba2a33a33b9885ec2795ad418bcf54735499d1 \
  --local-dir .m4max/Qwen4-35B-A3B-oQ4e-mtp
.venv/bin/hf download incoai/Qwen4-35B-A3B-DFlash2 config.json model.safetensors \
  --revision c57d1bbcaafd9d1f76926faeec721d46328d4272 \
  --local-dir .m4max/Qwen4-35B-A3B-DFlash2
```

仅用命令行运行原生 MTP 或低内存模式时，可以省略第二条下载命令。Qwen4 分词和图像预处理需要执行模型附带的 Python 代码，请只用可信目录。启动器按[固定清单](m4max/checkpoints.json)校验代码、配置、分片大小和所选外置草稿。以下校验命令使用默认目录。自定义路径的用法见[启动与切换](#启动与切换)。首次安装建议完整检查主干 SHA-256，会顺序读取约 35 GB。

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

- 加 `--check` 只检查选头与文件，不启动服务。自动模式优先使用可用的头，手动指定的头缺失时会报错。低内存与 DFlash2 不能组合。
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
