# Indexed

**看过一次，就应该能再次找到。**

Indexed 把主动添加的本机图片、视频、文档，以及在 YouTube / Bilibili 主动采集的视频片段，变成可搜索的多模态资料库。用自然语言找画面、片段和文字，结果保留文件位置、原始链接、时间码与文字摘录，方便人和 AI Agent 回到来源。

当前为测试阶段，主要面向本机使用。浏览器插件提供预发布 ZIP；完整应用尚未提供签名、公证和自动升级的正式安装包。

用 Intel Arc Pro B70 建本地项目库，可以直接看 [Windows 推理端和检索步骤](#windows-上用-b70-启动-wemm-推理端)。

## 能做什么

- **本机资料检索**：登记素材目录，索引图片、视频、纯文本、带文本层的 PDF 和 Word 文档。扫描版 PDF 暂不提供 OCR。
- **网页视频记忆**：Chrome 扩展在用户主动启用后采集视频画面及同期字幕；不作为视频下载器。
- **Dashboard、CLI 与 AI Skill**：共用应用服务和索引，让人和 Agent 检索同一份资料。
- **本地向量存储**：使用 zvec，按模型与向量空间隔离索引。
- **Apple 原生 embedding**：Swift helper 结合 Core ML 与 MLX，产品构建、模型准备和推理无需 Python、pip 或虚拟环境。

## 从源码启动

获取源码并启动：

```bash
git clone https://github.com/xiaotianfotos/indexed.git
cd indexed
npm ci
npm run build
./bin/indexed serve --open
```

以上为源码运行方式，使用 Node.js 20 或更新版本。

Dashboard 默认地址为 `http://127.0.0.1:18767`。首次启动后，先在“模型与数据库”完成 embedding 配置，再添加需要索引的素材目录。添加目录会开始扫描，可在“素材与扫描”中停止或关闭自动扫描。

可以使用下方的 Apple 原生后端，也可以配置外部 embedding 服务；后者会把处理的内容发送给你选择的服务。参考配置见 [config/indexed.example.json](config/indexed.example.json)。真实密钥只保存在本机配置中。

使用 `INDEXED_HOME` 可将配置、模型、数据和缓存放入指定的独立目录；请在配置与启动命令中保持一致。避免多个进程同时扫描同一个 zvec 目录。

## Apple Silicon 本地模型

当前真实模型验证设备为基础款 Apple M4 / macOS 26。其他芯片与系统版本尚需单独验证，尤其是编译后的 Core ML 模型与私有 ANE 路径。

在 Indexed 源码目录中构建原生 helper：

```bash
zsh native/apple-embedding/build_native_service.sh
```

模型与源码分开分发。使用 Indexed 专用的 **WeMM-Embedding-2B-Apple-Q8-G64** 模型包，约 2.50 GiB，包含 MLX Q8/G64 语言权重、Core ML 视觉编码器、tokenizer、模板及校验清单。这是基于 Tencent WeMM-Embedding-2B 的混合格式包，不能直接当作通用 mlx-lm 或 Transformers 模型使用。

模型已托管在 [魔搭 / ModelScope](https://modelscope.cn/models/xiaotianfotos/WeMM-Embedding-2B-Apple-Q8-G64)。下载完整文件并保留 `language/` 和 `vision/` 层级；校验清单也覆盖魔搭仓库的 `.gitattributes` 与 `configuration.json`。如通过 Git 获取，需取得实际 LFS 权重，并将文件导出到不含 `.git/` 的模型目录再校验。应用尚未实现自动下载。将下面的 `/path/to/model-package` 替换成该目录的绝对路径：

```bash
node scripts/prepare-apple-model-package.mjs --verify /path/to/model-package
./bin/indexed embedding configure \
  --binary "$PWD/native/apple-embedding/dist/apple-silicon/indexed-apple-embedding" \
  --model-package /path/to/model-package \
  --execution-mode B \
  --dimension 2048
./bin/indexed embedding validate --full
./bin/indexed embedding prepare
./bin/indexed serve --open
```

完整分发文件校验是上面的独立步骤；原生安装器另外校验 manifest 中的语言与视觉模型哈希。

| 模式 | 执行方式 | 定位 |
| --- | --- | --- |
| A | Core ML GPU 视觉 + MLX GPU 语言 | 性能基线 |
| B | 公开 Core ML CPU/ANE 视觉 + MLX GPU 语言 | 默认模式 |
| C | 在 B 的基础上，将部分语言 MLP 交给私有 ANE 路径 | 显式实验模式 |
| D | 在 C 的基础上，使用固定质量档案接管部分 GDN 计算 | 显式实验模式 |

A/B/C/D 共用一个模型包，均使用 Swift helper。Dashboard 的 A/C/D 入口需要开启实验选项；C/D 使用私有 Apple API，不能视为公开 API 支持承诺。实际设备路由与回退以诊断信息为准。

## Chrome 扩展与 Agent

从 [Releases](https://github.com/xiaotianfotos/indexed/releases) 下载 `indexed-extension-版本号.zip`，解压到一个固定目录。插件安装无需 Node.js 或自行编译：

1. 打开 Chrome 扩展管理页 `chrome://extensions`，开启“开发者模式”。
2. 点击“加载已解压的扩展程序”，选择解压后包含 `manifest.json` 的目录。
3. 在扩展设置中连接本机 Indexed 服务，在需要的视频上主动开启采集。

插件包不包含本机服务器、Apple 原生后端或模型；本机模式仍需按上方说明启动 Indexed。插件尚未上架 Chrome 商店，当前没有自动更新：将新版解压到原安装目录后，在扩展管理页点击重新加载。保留该目录及扩展的浏览器存储。

如需从源码构建，执行 `npm ci` 和 `npm run build` 后加载 `dist/extension/`。发行附件中的 `SHA256SUMS` 用于校验 ZIP。

CLI 示例：

```bash
./bin/indexed status
./bin/indexed assets libraries
./bin/indexed assets search "展示时间线编辑器的片段"
```

AI Agent 接口见 [Indexed Skill](skills/indexed/SKILL.md)。Skill 通过 CLI 调用应用服务，不承担应用运行时职责。

## 开发与数据边界

<details>
<summary>源码环境与按需依赖</summary>

- 源码运行使用 Node.js 20+，当前 GitHub CI 使用 Node.js 24。
- 视频处理使用 FFmpeg；带文本层的 PDF 提取使用 Poppler 的 `pdftotext`。这两个工具目前需要在本机另行准备，仅在使用对应功能时需要，纯文本检索无需安装。
- Apple 原生 helper 的源码构建需要支持 Swift 6.3 的 Xcode / Command Line Tools。
- 当前源码预览尚未提供统一打包这些依赖的安装程序。

</details>

应用代码使用 TypeScript；macOS helper 使用 Swift 与少量原生桥接。核心业务位于 `packages/core`，共享协议位于 `packages/contracts`，界面与 CLI 位于 `apps/`。

```bash
npm run check
npx playwright install chromium
npm run test:browser
```

修改原生 helper 后另运行 `npm run test:native`。默认原生协议测试使用合成输入，并不代表真实模型跨设备验收。当前 GitHub CI 执行 Ubuntu / Node.js 24 应用和浏览器检查；正式发行与完整硬件支持矩阵仍待完善。

维护者可运行 `npm run release:extension` 生成插件 ZIP 与校验文件。发布时，标签 `extension-v版本号` 必须匹配插件 manifest 的版本，并指向 `main` 已包含的提交。推送该标签会在检查通过后发布预发布版本；手动运行 Release 工作流并指定已有标签则创建草稿。流程不会覆盖已有 Release。

服务仅供本机使用。项目不会自动采集无关浏览内容；本地模式的索引和素材留在本机，外部模型或云存储的数据流取决于你启用的配置。

测试阶段不提供旧数据库迁移工具。遇到不兼容索引，请选择新的空存储目录并重新扫描；程序不会自动删除或改写旧目录。不同模型的 `embedding_space` 不能混用。

内部设计文档、基准报告和本地配置不随源码发布。根目录 README、许可证、第三方声明与功能性 Skill 保持公开。

历史 Python 服务、模型转换及离线参考工具已退出当前公开源码；现有模型包可直接由 Swift 后端加载。

## 按项目建立素材库（实验功能）

从素材盘上的项目根目录创建 `indexed.project.json`。用 `--root` 指定目录，后续命令也能从子目录定位最近的项目。这个入口独立于全局配置和浏览器历史。

```bash
./bin/indexed project init --root "$PROJECT" --dimension 4096
./bin/indexed project analyze --root "$PROJECT"
./bin/indexed project status --root "$PROJECT"
./bin/indexed project search '怎样收起雨伞' --root "$PROJECT" --track audio --limit 3
./bin/indexed project search --file "$VOICE_SAMPLE" --root "$PROJECT" --track image
```

- 首次分析前在配置里选 64、128、256、512、1024、2048 或 4096 维。WeMM-Embedding-Omni-9B 由单独启动的推理服务提供。服务在连续分析时保持模型常驻。需要 FFmpeg 和 ffprobe。原有 Apple 后端不受影响。
- 视频的第一条音轨和第一条画面轨各自切片，默认窗口 14 秒、步长 10 秒、每段 4 帧。图片整张编码。可在 `tracks` 数组加入 `text`，按每 1024 个字符处理 UTF-8 的 TXT、MD、SRT、VTT。不要在含敏感文档的目录开启不需要的模态。
- 素材库 `.indexed.vectors` 是带版本和校验的单文件快照，保存相对路径、文件大小和修改时间、区间与 FP32 向量。模型、处理器指纹、维度或切片参数不兼容时停止。保留原快照后可在新的项目目录重建。复扫跳过大小和修改时间都未变的文件。搜索会隐藏已删除或变更的文件。软链接、隐藏目录和含独立配置的子项目不参与上层扫描。
- 查询会把可用向量还原为 zvec 本地精确余弦索引。默认用临时目录，用完清理。可通过 `INDEXED_PROJECT_CACHE` 指定临时目录，或在常驻会话提供独立、可信的 `INDEXED_PROJECT_SESSION_CACHE` 复用本机检索缓存。后者由会话管理器在退出时清理。配置与索引包含项目数据，勿提交或公开。

### Windows 上用 B70 启动 WeMM 推理端

[可选示例](examples/wemm-omni)可以在一台 Windows 11 x64 电脑上完成切片、推理、建库和检索。此入口支持 Intel Arc Pro B70，使用 PyTorch XPU 和 BF16 加载 [WeMM-Embedding-Omni-9B](https://www.modelscope.cn/models/WeChat-Vision/WeMM-Embedding-Omni-9B)。先准备兼容的 Intel 显卡驱动、Node.js 22、FFmpeg、ffprobe 和 uv。启动时至少给 B70 留出 22 GiB 空闲显存。

**首次安装**　在可信的源码仓库根目录打开 PowerShell，先新建一个可写的文件夹，用于存放模型、环境和缓存。按提示粘贴文件夹的完整路径，不要加引号。把素材放在另一个项目目录。以下示例使用独立环境，原有 Apple 后端、标准构建和浏览器插件都无需安装它。

```powershell
$root = Read-Host '输入准备存放模型和缓存的目录'
if (-not (Test-Path -LiteralPath $root -PathType Container)) { throw '请先创建并选择一个目录' }
$root = (Resolve-Path -LiteralPath $root).Path
$env:UV_CACHE_DIR = "$root\cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "$root\envs\python"
$env:npm_config_cache = "$root\cache\npm"
$env:TEMP = $env:TMP = "$root\cache\tmp"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
npm.cmd ci
npm.cmd run build
$venv = "$root\envs\indexed-wemm"
if (Test-Path $venv) { throw "请先检查已有环境，避免覆盖" }
uv venv --python 3.12 $venv
$py = "$venv\Scripts\python.exe"
uv pip install --python $py --index https://download.pytorch.org/whl/xpu torch==2.14.0+xpu torchvision==0.29.0+xpu
uv pip install --python $py -r .\examples\wemm-omni\requirements.txt
uv pip check --python $py
& $py -B .\examples\wemm-omni\test_worker.py
```

**下载或复用模型**　先阅读模型仓库的许可证和代码。推理要执行模型自带的 Python 代码（`trust_remote_code=True`）。显式加 `--download` 才会从固定的 ModelScope 提交补齐缺失文件，完整下载约 18.96 GB，另需环境和缓存空间。已有模型请先省略 `--download` 做离线校验。模型位于数据目录下的 `models/WeChat-Vision/WeMM-Embedding-Omni-9B`。脚本按清单核对 28 个文件的 SHA-256，遇到不一致会停止，保留原文件。使用其他版本时请另选目录，勿忽略校验。

```powershell
& $py -B .\examples\wemm-omni\model_files.py --root $root --download
```

**每次启动**　在源码仓库根目录运行以下命令，选择安装时的数据目录。推理端离线加载模型，显示 `READY` 后，在当前窗口打开新的 PowerShell 会话。

```powershell
$root = Read-Host '输入 Indexed 的数据目录'
$py = Join-Path $root 'envs\indexed-wemm\Scripts\python.exe'
& $py -B .\examples\wemm-omni\worker.py --root $root --shell
```

**在新会话里检索**　按提示输入自己的素材目录。已有配置时跳过 `init`。建议先放一段带声音的短视频，把查询换成片中说过的一句话。查看结果里的 `path`、`start` 和 `end`，回到原片复听。`cosine` 是相似度，时间范围来自切片。

```powershell
$project = Read-Host '输入要检索的素材目录'
# 只在首次建库时初始化
node .\bin\indexed project init --root $project --dimension 4096
node .\bin\indexed project analyze --root $project
node .\bin\indexed project status --root $project
node .\bin\indexed project search '怎样收起雨伞' --track audio --limit 3 --root $project
# 另有语音样本和图片时，可用语音查图
$query = Read-Host '输入用作查询的语音文件路径'
node .\bin\indexed project search --file $query --track image --limit 3 --root $project
```

同一会话里可以反复查询，素材更新后再跑 `analyze`。输入 `exit` 退出子会话、清理临时检索缓存并释放显存。该会话持有临时访问口令，只运行可信命令。不要分享环境变量、向量文件或项目配置。模型和项目快照保留在磁盘上。

### 供 Agent 接入

可由可信父进程以 `--token-stdin` 代替 `--shell` 启动同一脚本。父进程向子进程标准输入写入一行随机密钥（例如 32 字节随机数的十六进制表示），刷新并保持管道打开。解析以 `READY ` 开头的一行 JSON，把其中的 `port` 和相同密钥仅传给 CLI 子进程。标准输入关闭后服务退出。不要把密钥放到命令行、日志、配置文件或素材里。

**推理服务接口**　Omni 服务独立启动，权重单独下载。项目模式从调用者的环境变量读取 `INDEXED_WEMM_PORT` 和 `INDEXED_WEMM_TOKEN`，仅访问 IPv4 回环地址，使用 Bearer 认证，禁止重定向。请在可信环境使用临时口令，避免写入项目文件。只把需检索的媒体发往受信任的服务。

- `GET /v1/info` 返回 `model`（WeMM-Embedding-Omni-9B）、`fingerprint`（权重、配置、分词器、处理器及运行版本的 64 位小写十六进制摘要）、`dimensions`（整数数组）。
- `POST /v1/embed` 使用 JSON，字段为 `model`、`fingerprint`、`dimension`、`operationId`、`timeoutMs` 和 `input`。请求头 `x-request-id` 要与 `operationId` 相同，超时预算为 1 至 600000 毫秒。请求体上限为 12 MiB。输入的 `type` 为 text、image、audio 或 video，`data` 分别为纯文本、单张 JPEG 的 Base64、16 kHz 单声道有符号小端 PCM16 的 Base64 或等间隔 JPEG 的 Base64 数组。视频另含区间时长 `input.seconds`。响应回传相同的前四个字段，并在 `vector` 中提供所选维度的小端 FP32 Base64。请使用模型的原生维度选项。

## English

Indexed is a local-first multimodal search application for explicitly added images, videos, documents, and user-selected YouTube / Bilibili video captures. Results retain source paths, URLs, timestamps, and text passages for both people and AI agents.

This is an early source preview for local-machine use. Build with Node.js 20+ using `npm ci && npm run build`, then run `./bin/indexed serve --open`. Configure an embedding backend before scanning. Local vector storage uses zvec; external embedding services receive the content you choose to process.

The browser extension is also available as a preview ZIP on [Releases](https://github.com/xiaotianfotos/indexed/releases). Extract it, enable Developer mode at `chrome://extensions`, and load the directory containing `manifest.json`. No build tools are needed to install the ZIP. The local server and Apple models are separate; extension updates currently require replacing the extracted files and reloading the extension.

The Apple Silicon backend uses Swift, Core ML, and MLX without a Python product dependency. B is the default; A is a GPU baseline and C/D are explicit private-ANE experiments. Real-model validation currently covers base M4 on macOS 26. The dedicated approximately 2.50 GiB WeMM model package is available separately on [ModelScope](https://modelscope.cn/models/xiaotianfotos/WeMM-Embedding-2B-Apple-Q8-G64). Preserve its directory layout, download actual LFS weights, and export files without Git metadata before verification. Signed releases, automatic model downloads, and broader hardware validation are not yet available.

The optional [Windows B70 example](examples/wemm-omni) runs a local WeMM-Embedding-Omni-9B worker for `indexed project`. It has a separate Python 3.12 / PyTorch XPU environment. Model weights and third-party model code are downloaded only by explicit request and verified against the pinned manifest. The standard application build does not install the worker.

## 许可证 / License

Indexed 源码采用 [Apache-2.0](LICENSE)。模型权重、第三方代码与原生依赖保留各自许可证；请同时阅读 [NOTICE](NOTICE) 和 [原生依赖声明](native/apple-embedding/THIRD_PARTY_NOTICES.md)。

This project is a community implementation, not an official Tencent or Apple release.
