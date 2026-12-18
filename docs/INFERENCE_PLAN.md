# 真实视频推理执行计划

日期：2026-11-11。范围：当前全部 24 个 lesion 样本、4 个官方模型，共 96 组视频/模型结果。保留原视频及人工标注，仅读取 `annotations/<样本>/00000.png`。

## 执行顺序

1. 核验视频、Mask、源码提交和主权重哈希；选择 GPU 1，并在启动模型前复查空闲显存。
2. 解码全部视频，建立共享的 RGB JPEG 帧缓存（quality=100、无色度抽样）。四个模型都读取同一缓存；SAM2/MedSAM2 使用官方 JPEG 目录入口，避免修改模型代码或新增解码依赖。缓存是派生输入，原视频不变；额外 JPEG 编码在来源记录中明确保存。
3. 先完成 SAM2 适配并在 `2_lesion1` 完整运行、验证导出；再依次接入和独立验证 Cutie、MedSAM2、XMem。
4. 使用各自环境的命令行子进程，按 SAM2 → Cutie → MedSAM2 → XMem 顺序运行全部样本。同一模型进程只加载一次权重，每个样本建立独立状态。有效的试运行结果可复用；输入/模型/适配配置变化时必须重新生成结果，保留旧结果。
5. 检查每份结果的帧数、尺寸、二值编码及 MP4 时间轴；保存首帧人工 GT、模型首帧结果、全部预测、叠加图和视频。
6. 汇总耗时，生成每个样本的同步四宫格 MP4 和总览页面；实现只读 outputs 的 Gradio 查看器，支持同步帧、透明度、GT、放大和耗时查看。

## 计时约定

- 新需求增加实际推理耗时记录，不计算分割准确率或 FPS。
- 使用 `time.perf_counter()`；计时段开始和结束执行 CUDA 同步，包含实际 GPU 工作完成时间。
- `model_load_s`：模型会话的导入/构建、权重读取与 GPU 搬运，仅按会话计一次。
- `initialization_s`：模型官方输入预处理、视频状态/首帧记忆建立及首帧 Mask 初始化。
- `propagation_s`：后续传播与将预测恢复、转换为 CPU 二值 Mask 的时间；SAM 系列官方传播生成器还返回第 0 帧。
- `tracking_s = initialization_s + propagation_s`：主要比较的单视频处理耗时，不含结果保存、叠加或视频编码。
- `mask_save_s`、`visual_export_s`：预测保存及可视化编码分别记录；`sample_total_s` 为该样本在工作进程中的总处理时间，不重复摊入共享加载耗时。
- 公共视频解码/帧缓存准备、独立进程启动和全部任务墙钟时间另存。第一次调用含冷启动开销，无固定 warm-up；数值是此次机器负载下的实测，不作为独占硬件基准。
- 各模型保留其原生输入设置：SAM 2.1 Large 1024/BF16，MedSAM2 512/BF16，Cutie 最短边上限 480/FP16，XMem 最短边 480/FP16。

## 输出与验收

每份结果：`outputs/<样本>/<模型>/{masks,overlays,result.mp4,first_frame_gt.png,first_frame_prediction.png,timings.json,result.json,inference.log}`。

汇总：`outputs/timings.csv`、`outputs/timing_summary.json`、`outputs/REPORT.md`、`outputs/index.html`，每样本另有 `comparison.mp4` 和代表帧预览。

验收要求：96 组均记录明确成功或失败；成功结果帧数与视频相同、Mask 为原始 768×576 的 0/255 PNG，视频保持 5 帧/秒；四宫格同一时间显示同一帧。空 Mask 帧仅列为观察提示，不用后续 GT 评估或修正。失败保存异常与日志，不能借用旧成功状态。
