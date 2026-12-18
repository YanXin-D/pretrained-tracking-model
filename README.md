# baseline-test-lesion

肝脏超声视频病灶分割追踪测试工程。给定一段视频和病灶的**首帧人工 Mask**，分别使用 SAM2、Cutie、MedSAM2 和 XMem 自动追踪后续帧，最终通过可视化人工比较边界变化与追踪稳定性。

使用官方预训练权重进行 Zero-shot VOS 测试，不训练、不微调，不计算 Dice、IoU、J&F 或推理 FPS。按最新需求记录实际推理耗时。每个模型独立使用同一份人工首帧标注进行初始化。

**当前进度：24 个真实病灶样本 × 4 个模型的 96 组推理全部完成，结果、同步四宫格视频和耗时报告已生成；Gradio 查看器可直接读取现有结果。**

快速入口：[最终 Review / 明日查阅指南](REVIEW.md) · [结果报告](outputs/REPORT.md) · [静态总览](outputs/index.html) · [逐样本时间 CSV](outputs/timings.csv) · [执行计划](docs/INFERENCE_PLAN.md) · [详细 Review](docs/INFERENCE_REVIEW.md)。

## 1. Pipeline 总览

```mermaid
flowchart TD
    A["原始超声帧：按数字编号分组"] --> B["按帧号排序，合成 5 帧/秒视频"]
    C["原始病灶标注：每个 lesion 一组"] --> D["仅提取各 lesion 的首帧 Mask"]
    B --> E["标准样本：视频 + 对应首帧 Mask"]
    D --> E
    E --> F["逐帧解码，检查视频与 Mask 匹配"]
    F --> G["独立子进程顺序运行四个模型"]
    G --> H["逐帧 Mask、叠加图、结果视频"]
    H --> I["Gradio 四宫格同帧对比，人工观察"]
```

**数据整理、真实视频推理、结果导出与网页对比流程均已跑通。**

| 步骤 | 处理过程 | 产物 |
|---|---|---|
| ① 整理数据 | 按数字帧号合成视频，每个 lesion 建立一个样本，只取其首帧标注 | `data/videos/`、`data/annotations/` |
| ② 初始化模型 | 解码视频，将人工 Mask 传给模型的首帧初始化接口 | 该模型独立的推理状态 |
| ③ 自动追踪 | 使用各模型官方传播机制处理全部后续帧，不提供后续人工标注 | 每一帧的预测 Mask |
| ④ 导出结果 | 恢复原始尺寸，生成二值 Mask、叠加图与追踪视频 | `outputs/<样本ID>/<模型名>/` |
| ⑤ 人工对比 | 四个模型显示相同帧，观察病灶丢失、边界漂移和追踪连续性 | 人工观察结果 |

四个模型按 **SAM2 → Cutie → MedSAM2 → XMem** 顺序启动。每个模型从同一份视频和人工首帧 Mask 开始，完成后退出进程，再运行下一个模型；模型之间不传递预测 Mask。

同一模型进程会复用已加载权重，但每个视频重新创建独立追踪状态。所有模型读取统一的高质量 JPEG 帧缓存（quality=100、subsampling=0）；原视频和标注不变。

## 2. 数据如何组织

### 标准输入

视频文件名与标注目录名必须使用相同的样本 ID。例如：

```text
data/
├── videos/
│   ├── 12_lesion1.mp4
│   └── 12_lesion2.mp4
├── annotations/
│   ├── 12_lesion1/
│   │   └── 00000.png
│   └── 12_lesion2/
│       └── 00000.png
└── import_manifest.json
```

`12_lesion1` 表示编号 12 视频中的第 1 个病灶。同一视频包含多个病灶时，为每个病灶建立独立样本：视频内容相同，首帧 Mask 分别对应各自的病灶。

首帧 Mask 为单通道 PNG：背景 **0**，目标病灶 **255**，尺寸与视频首帧一致。推理输入目录中只保留 `00000.png`。

### 当前已入库数据

| 项目 | 当前数据 |
|---|---|
| 原始图像 | 17 组，共 364 帧 |
| 独立病灶样本 | 24 个，每个样本对应一段视频和一份首帧 Mask |
| 视频格式 | H.264 MP4，768×576，5 帧/秒 |
| 标注规则 | 每个 lesion 单独保存，排除 vessel 血管标注 |
| 入库检查 | 全部视频已回读，帧数、分辨率、帧率与视频/Mask 配对检查通过 |

原始数据位于工程外层的 `../data/images/FNH/<数字编号>/` 和 `../data/masks/`，保持不变。导入时按帧序建立如下对应关系：

```text
源图片 000001.png  →  视频第 0 帧  ←  源标注 0000000.png
                                          ↓
                              annotations/<样本ID>/00000.png
```

5 帧/秒是用户指定的重建播放速度；源图像未提供原始采集帧率和时间戳。视频保留原始尺寸，采用 CRF 12 有损压缩，原始 PNG 仍可追溯。编号 36、37 的图像序列相同，分别保留各自编号与病灶标注。

来源映射和哈希见 [导入清单](data/import_manifest.json)，回读结果见 [数据检查报告](logs/data_import_validation_20261111.json)。导入脚本为 [import_frame_sequences.py](scripts/import_frame_sequences.py)，已导入的数据无需再次合成；脚本会拒绝覆盖已有文件。

## 3. 四个模型如何接入

各模型使用自己的官方实现，外部适配器负责读取统一输入、调用首帧初始化和传播接口，以及把结果恢复成原尺寸二值 Mask。

| 模型 | 已部署的官方视频权重 | 已验证的调用方式 |
|---|---|---|
| SAM 2.1 Large | `sam2.1_hiera_large.pt` | 视频状态初始化 → 添加首帧 Mask → 视频传播 |
| Cutie | `cutie-base-mega.pth` | 首帧 Mask 写入记忆 → 后续帧 `InferenceCore.step()` |
| MedSAM2 | `MedSAM2_latest.pt` | 使用 MedSAM2 自身仓库的视频预测器初始化与传播 |
| XMem | `XMem.pth` | 标签映射与首帧记忆初始化 → 后续帧 `InferenceCore.step()` |

四个模型分别使用 `.envs/<模型名>/bin/python`，由各自独立的 Python 环境运行。SAM2 与 MedSAM2 的 `sam2` 包因此相互隔离；统一外部输入输出时保留模型原有的内部推理机制。

上述接口已分别通过独立试运行，并完成当前全部 24 个真实样本。适配器位于 `src/models/`，模型内部传播机制保留官方实现。实际源码提交、checkpoint、配置和解释器路径见 [models.yaml](configs/models.yaml)；环境版本、安装复现、检查命令与许可证见 [部署说明](docs/DEPLOYMENT.md)。

## 4. 结果如何保存和查看

每份结果保存在：

```text
outputs/<样本ID>/<模型名>/
├── masks/          # 每一帧的 0/255 二值 PNG
├── overlays/       # 原始帧与预测 Mask 叠加后的 JPG
├── result.mp4      # 完整追踪视频
├── first_frame_gt.png
├── first_frame_prediction.png
├── timings.json    # 初始化、传播、导出等耗时
└── result.json     # 状态、输入/模型来源、配置和空 Mask 提示
```

模型名为 `sam2`、`cutie`、`medsam2` 或 `xmem`。输出覆盖全部输入帧，保持 5 帧/秒和 768×576，并分别保存首帧人工 GT 和模型预测。每个样本另有 `comparison.mp4` 和 `comparison_preview.jpg`，四个面板严格使用相同帧号。

Gradio 网页采用 2×2 布局，支持同步播放/暂停、前后逐帧、帧号跳转、Mask 开关、透明度、首帧 GT、单模型放大和推理时间查看。切换视频直接读取 `outputs/`，缺少结果时显示提示，不自动启动 GPU 推理。

```bash
# 在工程根目录执行；入口会自动使用独立 viewer 环境。
python app/app.py
```

服务默认监听服务器的 `127.0.0.1:7860`。远程 SSH 使用时，在 VS Code「端口」面板转发 7860，再用本机浏览器打开 `http://127.0.0.1:7860`。服务已启动时直接访问，不需要重复启动。

## 5. 当前可以做什么，下一步做什么

| 工作 | 状态 |
|---|---|
| GPU、驱动、CUDA 与磁盘检查 | 已完成 |
| 四模型独立环境、官方权重、合成序列验证 | 已完成 |
| 视频合成与首帧病灶标注入库 | 已完成，24 个样本 |
| SAM2 完整真实视频追踪与输出核对 | 已完成，24 个样本 |
| Cutie / MedSAM2 / XMem 正式适配 | 已完成，各 24 个样本 |
| 统一批量推理与 Gradio 网页 | 已完成 |
| 输出完整性与同步验证 | 已通过，2012 张预测 Mask、96 段结果视频、24 段对比视频 |
| 四模型完整视频人工比较 | 可通过网页逐帧观察；部分空预测已标注 |

统一入口如下。默认只复用来源匹配的完整结果；`--force` 会先归档旧结果，再重新推理：

| 用途 | 命令 |
|---|---|
| 单样本四模型 | `python scripts/run_all_models.py --video 12_lesion1 --gpu 1` |
| 全部样本四模型 | `python scripts/run_all_models.py --all --gpu 1` |
| 仅运行某模型 | `python scripts/run_all_models.py --video 12_lesion1 --models sam2 --gpu 1` |
| 强制复测并归档旧结果 | `python scripts/run_all_models.py --all --gpu 1 --force` |
| 重建对比视频与报告 | `python scripts/build_report.py` |
| 独立检查已有输出 | `python scripts/verify_outputs.py` |
| 启动对比网页 | `python app/app.py` |

运行前通过 `nvidia-smi` 确认指定 GPU 的可用显存。本次使用 GPU 1，四个模型顺序运行。

### 推理时间怎么读

`tracking_s` 为 CUDA 同步后的「初始化 + 传播」墙钟时间，包含模型内部预处理和 CPU 二值 Mask 转换，不含权重加载与结果导出。模型加载按 `session_id` 去重统计，同一会话的加载时间不重复算到每个视频。

| 模型 | 24 个样本追踪合计 | 平均每样本 |
|---|---:|---:|
| SAM 2.1 Large | 29.441 秒 | 1.227 秒 |
| Cutie | 9.570 秒 | 0.399 秒 |
| MedSAM2 | 12.367 秒 | 0.515 秒 |
| XMem | 8.292 秒 | 0.345 秒 |

本次批量运行墙钟时间约 176.807 秒，包含进程启动、追踪、保存和导出；部分试运行结果复用，详情见 [时间汇总](outputs/timing_summary.json)。各模型使用原生输入尺寸和精度，第一次调用含冷启动，以上数值为本次单次实测，不是独占硬件基准。逐样本数据见 [timings.csv](outputs/timings.csv)。

## 6. 工程入口索引

工程根目录：`/ssd/dyx/baseline-test-lesion/liver_us_tracking_benchmark`。

| 位置 | 用途 |
|---|---|
| [data/](data/) | 已准备的视频、首帧 Mask 和导入清单 |
| [configs/](configs/) | 默认约定、GPU 设置与模型来源配置 |
| [scripts/](scripts/) | 数据导入、推理调度、报告与验证入口 |
| [src/](src/) | 数据、四模型适配、推理和可视化模块 |
| [app/](app/) | Gradio 只读查看器 |
| [outputs/](outputs/) | 真实视频预测、对比视频与时间报告 |
| [logs/](logs/) | 部署、数据导入和检查记录 |
| [envs/locks/](envs/locks/) | 各模型依赖锁与工具链来源 |

基础环境保持原样。模型代码位于 `third_party/`，权重位于 `checkpoints/`；详细部署信息集中在 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。
