# baseline-test-lesion：最终 Review 与明日查阅指南

完成日期：**2026-11-11**（Asia/Shanghai）。供 **2026-11-12** 查阅。

## 1. 当前完成到哪里

**24 个病灶样本 × 4 个官方模型，共 96 组推理全部完成，输出完整性检查通过。**

已完成数据整理、四模型独立环境部署、首帧 Mask 初始化与完整视频传播、结果导出、耗时统计、四宫格对比和 Gradio 查看器。接下来可直接观察已有结果，无需重新推理。

整个过程只使用对应病灶的人工首帧 Mask，没有使用后续人工标注、其他模型预测初始化、训练或微调。基础 Python 环境和四个模型的官方核心源码保持原样；MedSAM2 的本地 CUDA 编译二进制变化已单独记录。

## 2. 明天怎么打开结果

1. 通过 VS Code Remote SSH 连接服务器，在「端口」面板转发 **7860**。
2. 用本机浏览器打开 **http://127.0.0.1:7860**。本次结束前服务已通过页面和接口验证。
3. 若服务没有运行，在远程终端执行：

```bash
cd /ssd/dyx/baseline-test-lesion/liver_us_tracking_benchmark
python app/app.py
```

入口自动使用独立 viewer 环境，不需要手动激活环境。如果提示端口已占用，先访问已有服务，避免重复启动。

网页可以切换 24 个样本，四模型同步播放/暂停、上一帧/下一帧、帧号跳转、Mask 显隐和透明度调整、显示首帧人工 GT、单模型放大，并查看当前样本各模型的推理时间。查看器只读已有结果，不启动模型。

也可以直接查阅：[结果报告](outputs/REPORT.md)、[静态视频总览](outputs/index.html)、[示例四宫格 MP4](outputs/2_lesion1/comparison.mp4)。

## 3. 推理时间

| 模型 | 样本数 | 追踪合计 | 平均每样本 |
|---|---:|---:|---:|
| SAM 2.1 Large | 24 | 29.441 秒 | 1.227 秒 |
| Cutie | 24 | 9.570 秒 | 0.399 秒 |
| MedSAM2 | 24 | 12.367 秒 | 0.515 秒 |
| XMem | 24 | 8.292 秒 | 0.345 秒 |

追踪时间为 CUDA 同步后的墙钟时间，包含模型官方预处理、首帧初始化、传播及 CPU Mask 转换，排除权重加载和结果导出。各模型的原生尺寸与精度不同，首次调用含冷启动；这些是本次实测值。

本次批量任务墙钟时间约 **176.807 秒**，包含进程启动、加载、追踪、保存和导出，不包含此前独立试跑、后续四宫格制作或网页开发。有效结果中 XMem 复用一个已完成的试跑样本，其余为批量生成结果。

- [逐样本时间 CSV](outputs/timings.csv)：96 行，每个样本/模型独立记录。
- [时间汇总 JSON](outputs/timing_summary.json)：包含初始化、传播、导出、模型加载会话及批次记录。
- `model_session_load_s` 是共享加载时间，需按 `session_id` 去重，不要逐行累加。

## 4. 建议优先观察哪些样本

建议先看 `2_lesion1` 熟悉操作，再看 `12_lesion1`～`12_lesion4` 核对同一视频中不同追踪目标，最后重点查看下列存在空预测帧的样本：

| 模型 | 空预测帧数 | 涉及样本 |
|---|---:|---|
| SAM2 | 1 | `4_lesion1` |
| Cutie | 19 | `4_lesion1`、`7_lesion2`、`8_lesion1`、`8_lesion2`、`30_lesion1` |
| MedSAM2 | 12 | `10_lesion1`、`30_lesion1` |
| XMem | 7 | `7_lesion2`、`8_lesion2`、`30_lesion1` |

“空预测”表示该帧没有输出前景，是人工观察提示。具体帧号位于各结果 `result.json` 的 `empty_mask_frames`。应结合完整连续视频查看边界漂移、目标消失和恢复情况；没有使用后续 GT 计算准确率。

四张末帧概览覆盖全部 24 个样本：[概览 1](outputs/overview_01.jpg)、[概览 2](outputs/overview_02.jpg)、[概览 3](outputs/overview_03.jpg)、[概览 4](outputs/overview_04.jpg)。编号 36、37 的源视频相同、目标标注不同，按各自编号保留。

## 5. 结果文件在哪里

```text
outputs/<样本ID>/<模型名>/
├── masks/                       # 全部逐帧 0/255 Mask
├── overlays/                    # 全部逐帧叠加 JPG
├── result.mp4                   # 单模型追踪视频
├── first_frame_gt.png           # 人工首帧标注
├── first_frame_prediction.png   # 模型首帧输出
├── timings.json                 # 分阶段秒数
├── result.json                  # 状态、来源、配置、空预测帧号
└── inference.log

outputs/<样本ID>/comparison.mp4   # 四模型同帧四宫格
```

独立检查覆盖 **2012 张预测 Mask、2012 张叠加图、96 段单模型视频和 24 段对比视频**。Mask 为原始 768×576 的单通道 0/255 PNG，单模型视频保持 5 帧/秒；所有 MP4 的帧数、分辨率与时间戳已回读核对。5 帧/秒为用户指定的重建播放速度。

## 6. 保留的证据与后续操作

- [执行计划](docs/INFERENCE_PLAN.md)
- [详细推理 Review](docs/INFERENCE_REVIEW.md)：计时口径、配置、异常恢复与复现限制。
- [输出完整性检查](outputs/verification.json)
- [查看器接口检查](logs/viewer_validation_20261111.json)
- [最终环境与源码审计](logs/final_inference_audit_20261111.json)
- [正式批次记录](logs/inference/20261111T085817Z-ecd840/run.json)

本次曾遇到 XMem 调度层缺少 PyYAML 和旧 Gradio Web 依赖不兼容，均已解决并保留失败日志：配置解析移到调度器，网页使用新增的独立 viewer 环境，四个模型环境未因此改动。

明天优先进行人工查看。若只重建报告或复核文件，可分别执行 `python scripts/build_report.py`、`python scripts/verify_outputs.py`，均不会执行 GPU 模型推理。确需重新计时，先确认 GPU 占用，再使用 `python scripts/run_all_models.py --all --gpu 1 --force`；该操作会归档旧结果并重新运行。

当前视频仅 8–45 帧，完整长时记忆行为和长期追踪质量仍需更长视频验证。更换依赖或模型设置后，应强制复测并保留环境快照，不将旧缓存时间作为新环境时间。
