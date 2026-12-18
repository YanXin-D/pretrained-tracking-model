# 部署与复现说明

本文保留四个独立模型环境的部署信息。项目数据流、输入输出和开发进度见 [项目 README](../README.md)。以下命令均在工程根目录执行。

## 已部署环境

工程目录：`/ssd/dyx/baseline-test-lesion/liver_us_tracking_benchmark`。

| 模型 | Python | PyTorch / torchvision | NumPy | 官方视频权重 | 状态 |
|---|---|---|---|---|---|
| SAM 2.1 Large | 3.10.12 | 2.5.1+cu124 / 0.20.1+cu124 | 1.26.4 | sam2.1_hiera_large.pt | 首帧 Mask + 三帧传播通过 |
| Cutie | 3.10.12 | 2.5.1+cu124 / 0.20.1+cu124 | 1.26.4 | cutie-base-mega.pth | 首帧 Mask + 三帧传播通过 |
| MedSAM2 | 3.12.13 | 2.5.1+cu124 / 0.20.1+cu124 | 2.1.3 | MedSAM2_latest.pt | 首帧 Mask + 三帧传播通过 |
| XMem | 3.10.12 | 2.5.1+cu124 / 0.20.1+cu124 | 1.26.4 | XMem.pth | 首帧 Mask + 三帧传播通过 |

每个解释器位于 `.envs/<模型>/bin/python`，均不继承系统 site-packages。SAM2 和 MedSAM2 各自在自己的环境导入各自仓库的 `sam2` 模块。XMem 上游没有 setup.py/pyproject.toml，因此仅在其独立环境写入源码路径 `.pth`，不修改上游推理实现。

系统 Python、基础 PyTorch 和系统 CUDA 12.6 保留。uv 0.11.14、Python 3.12.13 和 CUDA 12.4 编译工具链均放在工程内部。CUDA 扩展针对 L40S 的计算能力 8.9 编译；迁移至其他 GPU 架构时应重新编译。只在安装子进程中设置 CUDA_HOME/CPATH 等变量，不修改 shell 启动文件。

## 安装来源和锁定

- `envs/<模型>.in`：从官方依赖提取的输入与显式版本约束。
- `envs/locks/<模型>.txt`：安装前解析的完整依赖锁，含 SHA256。
- `envs/locks/pylock.<模型>.toml`：指定 Python/Linux 平台的发行文件 URL 和哈希。
- `envs/locks/cuda-toolchain.json`：项目内 NVIDIA CUDA 12.4 工具链版本、来源和哈希。
- `envs/locks/thinplate-source.json`：Cutie/XMem 所需 Git 依赖的固定提交与本地 wheel 哈希。
- `logs/deployment/<模型>_deployment.json`：官方仓库提交、权重 SHA256、配置、实际依赖和测试报告位置。
- `logs/deployment/<模型>_installed.txt`：实际环境的完整 freeze。

依赖先锁定并按哈希安装，之后安装官方源码时使用 `--no-deps --no-build-isolation`，防止安装步骤替换已经锁定的 PyTorch。依赖发行文件保存在 `.cache/wheelhouse`。`thinplate` 的锁引用本工程绝对路径；移动工程后需更新此本地 wheel 路径并重新生成锁，不要直接套用旧绝对路径。

依赖同步后需重新执行对应官方源码安装，因为依赖锁不包含模型本身：

```bash
# 在工程根目录执行；示例为 SAM2。
UV_CACHE_DIR="$PWD/.cache/uv" .tools/python/bin/uv pip sync \
  --python .envs/sam2/bin/python --no-build-isolation --no-index \
  --find-links .cache/wheelhouse --require-hashes envs/locks/sam2.txt
python scripts/install_official.py sam2
```

其他环境将 `sam2` 换成 `cutie`、`medsam2`、`xmem`。四个环境互不依赖；共享的下载缓存用于减少重复下载。当前缓存和已检出的固定源码应保留，以便离线复现。

## 权重和许可证

完整下载地址、配置和文件哈希见 `configs/models.yaml` 及部署记录。SAM2 权重与 Meta 官方 Hugging Face 发布的完整 SHA256 相符；Cutie 与官方下载脚本给出的 MD5 相符；MedSAM2 与固定 Hugging Face 提交中的 LFS SHA256 相符。XMem 官方脚本没有提供校验值，本地记录了完整 SHA256，并已通过官方严格权重加载和推理检查。

Cutie/XMem 官方构造函数还需加载 ImageNet ResNet18/50 初始化文件。这些文件来自 PyTorch 官方下载地址，放在各自 checkpoint 目录；最终所有模型参数均由完整 VOS 权重覆盖，检查脚本验证了参数覆盖情况。没有用图像分割权重替代视频模型，也没有使用其他模型的预测 Mask。

| 模型 | 源码许可证 | 权重许可来源 |
|---|---|---|
| SAM2 | Apache-2.0，另保留 connected-components 第三方许可 | [官方 README 明确将 checkpoints 列为 Apache-2.0](https://github.com/facebookresearch/sam2#license) |
| Cutie | MIT | [官方仓库/Release](https://github.com/hkchengrex/Cutie/releases/tag/v1.0)，未另行声明独立权重许可证 |
| MedSAM2 | Apache-2.0 | [官方权重卡标注 CC-BY-SA-4.0](https://huggingface.co/wanglab/MedSAM2/blob/e4a6f35edd7e091619cbc0750f462f1574e23955/README.md) |
| XMem | MIT | [官方仓库/Release](https://github.com/hkchengrex/XMem/releases/tag/v1.0)，未另行声明独立权重许可证 |

MedSAM2 上游仓库跟踪了预编译的 `sam2/_C.so`。官方安装流程为本机 PyTorch/CUDA 重新编译后，该二进制显示为 Git 修改；Python/CUDA 核心源码没有改动。本地二进制哈希与这一差异已单独写入最终审计报告，不将构建产物变化隐藏为干净工作树。

## 独立安装验证

以下命令依次执行，每个进程退出后再执行下一个。GPU 5 是本次使用的设备；复测前用 nvidia-smi 确认可用显存，必要时替换 GPU 编号。

```bash
CUDA_VISIBLE_DEVICES=5 .envs/sam2/bin/python scripts/smoke_sam2.py
CUDA_VISIBLE_DEVICES=5 .envs/cutie/bin/python scripts/smoke_cutie.py
CUDA_VISIBLE_DEVICES=5 .envs/medsam2/bin/python scripts/smoke_medsam2.py
CUDA_VISIBLE_DEVICES=5 .envs/xmem/bin/python scripts/smoke_xmem.py
```

检查使用确定性的三帧合成图像和单独的首帧二值 Mask，调用各模型官方初始化和传播 API。后续帧不提供标注；检查权重完整性、有限输出、帧序号、原始 255×341 尺寸和 0/255 PNG。Cutie/XMem 还检查内部缩放后的输出恢复。SAM2/MedSAM2 额外运行 CUDA connected-components 扩展。

报告与合成 PNG 位于 `logs/deployment/smoke/<模型>/`，不放入真实数据或 benchmark outputs。**这些是安装和接口检查，不代表真实超声视频的追踪效果验证。** 不训练、不微调、不计算 Dice、IoU、J&F 或 FPS。

四个环境的 `python -m pip check` 均已通过。可用基础解释器运行 `python scripts/audit_deployment.py` 重新检查基础环境快照、上游源码差异、提交、依赖锁和已保存的合成 Mask，不会再次执行 GPU 推理。

下载期间发生过 SSL 错误、超时和分段不完整；已通过重试、断点续传和文件哈希检查恢复。原始失败日志与成功日志均保留在 `logs/deployment`。

## 2026-11-11：真实推理与查看器环境

四个模型环境和权重保持原版本，已经完成当前 24 个样本的 96 组推理。新的执行入口、计时口径与结果位置见 [README](../README.md)、[执行计划](INFERENCE_PLAN.md)和[推理 Review](INFERENCE_REVIEW.md)。

调度器和 CPU 视频导出使用已有 Cutie 环境。调度器负责读取 YAML，并将 JSON 配置快照传给模型进程，因此没有为了应用配置解析向 XMem 环境额外安装 PyYAML。

原 Cutie 环境中的 Gradio 3.50.2 与其解析到的较新 FastAPI/Starlette 存在模板接口不兼容，页面探测报错。该问题不影响 Cutie 推理。为保持四个模型环境不变，新增独立的 `.envs/viewer`，锁定 Gradio 4.44.1、FastAPI 0.115.0、Starlette 0.38.6、Pydantic 2.9.2 等依赖。输入约束见 `envs/viewer.in`，完整锁见 `envs/locks/viewer.txt` 和 `envs/locks/pylock.viewer.toml`。

`python app/app.py` 自动切换至 viewer 解释器。服务只监听 localhost，关闭公开分享和 Gradio 分析上报。页面、队列接口、逐帧控制、播放/暂停、GT、放大与缺失结果提示的检查记录见 [viewer_validation_20261111.json](../logs/viewer_validation_20261111.json)。

可在工程根目录同步查看器依赖：

```bash
UV_CACHE_DIR="$PWD/.cache/uv" .tools/python/bin/uv pip sync \
  --python .envs/viewer/bin/python --no-build-isolation --no-index \
  --find-links .cache/wheelhouse --require-hashes envs/locks/viewer.txt
```
