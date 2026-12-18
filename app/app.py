"""Local, read-only synchronized comparison of the saved inference results."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".envs/viewer/bin/python"
if Path(sys.prefix).resolve() != (ROOT / ".envs/viewer").resolve():
    if not PYTHON.exists():
        raise SystemExit("Missing isolated viewer environment; see docs/DEPLOYMENT.md")
    os.execv(str(PYTHON), [str(PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["NO_PROXY"] = ",".join(filter(None, [os.environ.get("NO_PROXY", ""), "127.0.0.1", "localhost"]))
sys.path.insert(0, str(ROOT))

import argparse
import json
import gradio as gr
from src.visualization.viewer_data import ResultReader
from src.visualization.render import MODEL_NAMES

reader = ResultReader(ROOT)


def build_app():
    samples = reader.samples()
    if not samples:
        raise RuntimeError("data/videos 中没有视频")
    initial = reader.render(samples[0], 0)

    def render(sample, index, show_mask, alpha, show_gt, focus):
        value = reader.render(sample, index, show_mask, alpha, show_gt, focus)
        return [*[value["panels"][m] for m in MODEL_NAMES], value["zoom"],
                gr.update(value=value["gt"], visible=bool(show_gt)), value["info"], value["times"],
                gr.update(value=value["index"], maximum=value["frame_count"] - 1), value["index"], value["index"]]

    def jump(sample, index, show_mask, alpha, show_gt, focus):
        return [*render(sample, index, show_mask, alpha, show_gt, focus), gr.Timer(active=False), False]

    def select(sample, show_mask, alpha, show_gt, focus):
        return jump(sample, 0, show_mask, alpha, show_gt, focus)

    def next_frame(sample, index, show_mask, alpha, show_gt, focus):
        return jump(sample, index + 1, show_mask, alpha, show_gt, focus)

    def previous_frame(sample, index, show_mask, alpha, show_gt, focus):
        return jump(sample, index - 1, show_mask, alpha, show_gt, focus)

    def play(sample, index, show_mask, alpha, show_gt, focus):
        data = reader.metadata(sample)
        if index >= data["frame_count"] - 1:
            index = 0
        interval = data["fps_denominator"] / data["fps_numerator"]
        return [*render(sample, index, show_mask, alpha, show_gt, focus), gr.Timer(interval, active=True), True]

    def tick(sample, index, show_mask, alpha, show_gt, focus, playing):
        if not playing:
            return [gr.skip()] * 13
        last = reader.metadata(sample)["frame_count"] - 1
        index = min(index + 1, last)
        return [*render(sample, index, show_mask, alpha, show_gt, focus),
                gr.Timer(active=False) if index == last else gr.skip(), index < last]

    def refresh(sample, show_mask, alpha, show_gt, focus):
        reader.clear()
        return select(sample, show_mask, alpha, show_gt, focus)

    with gr.Blocks(title="肝脏超声病灶追踪对比", analytics_enabled=False,
                   css=".gradio-container{max-width:1500px!important} .model-panel{min-height:280px}") as demo:
        gr.Markdown("# 肝脏超声病灶追踪对比\n四个模型显示同一帧。红色为预测病灶；只读已保存结果，切换视频不会重新推理。")
        with gr.Row():
            sample = gr.Dropdown(samples, value=samples[0], label="视频 / 病灶样本", scale=3)
            refresh_button = gr.Button("刷新已保存结果", scale=1)
        with gr.Row():
            show_mask = gr.Checkbox(True, label="显示预测 Mask")
            alpha = gr.Slider(0, 1, value=0.45, step=0.05, label="Mask 透明度")
            show_gt = gr.Checkbox(False, label="显示首帧人工 GT")
        info = gr.Markdown(initial["info"])
        with gr.Row():
            previous = gr.Button("上一帧")
            play_button = gr.Button("播放", variant="primary")
            pause_button = gr.Button("暂停")
            following = gr.Button("下一帧")
        with gr.Row():
            position = gr.Slider(0, initial["frame_count"] - 1, value=0, step=1, label="帧号（从 0 开始）", scale=4)
            jump_number = gr.Number(0, precision=0, label="跳转帧号", scale=1)
            jump_button = gr.Button("跳转", scale=1)
        displays = []
        for models in [("sam2", "cutie"), ("medsam2", "xmem")]:
            with gr.Row():
                for model in models:
                    displays.append(gr.Image(initial["panels"][model], label=MODEL_NAMES[model], interactive=False,
                                             format="jpeg", elem_classes="model-panel"))
        gr.Markdown("### 本样本推理时间\n追踪时间 = 初始化 + 传播，已同步 CUDA；不包含权重加载和结果导出。单位：秒。")
        timings = gr.Dataframe(initial["times"], headers=["模型", "追踪", "初始化", "传播", "状态"],
                               datatype=["str", "number", "number", "number", "str"], interactive=False)
        with gr.Accordion("单模型放大 / 首帧人工 GT", open=False):
            focus = gr.Dropdown(list(MODEL_NAMES), value="sam2", label="选择放大模型")
            zoom = gr.Image(initial["zoom"], label="放大视图（与四宫格同帧）", interactive=False, format="jpeg")
            gt = gr.Image(label="首帧人工 GT（绿色，固定为第 0 帧）", visible=False, interactive=False, format="jpeg")
        with gr.Accordion("完整四宫格视频 / 时间明细下载", open=False):
            comparison = gr.Video(reader.comparison(samples[0]), label="同步四宫格 MP4", interactive=False)
            csv_path = ROOT / "outputs/timings.csv"
            gr.File(str(csv_path) if csv_path.exists() else None, label="下载逐样本时间 CSV", interactive=False)
            summary_path = ROOT / "outputs/timing_summary.json"
            if summary_path.exists():
                summary = json.loads(summary_path.read_text())
                lines = ["| 模型 | 已完成样本 | 追踪合计（秒） |", "|---|---:|---:|"]
                for name, value in summary["models"].items():
                    lines.append(f"| {MODEL_NAMES[name]} | {value['samples']} | {value['tracking_total_s']:.3f} |")
                gr.Markdown("\n".join(lines))
        frame_state, playing = gr.State(0), gr.State(False)
        timer = gr.Timer(0.2, active=False)
        visible_inputs = [sample, frame_state, show_mask, alpha, show_gt, focus]
        rendered = [*displays, zoom, gt, info, timings, position, jump_number, frame_state]
        controlled = [*rendered, timer, playing]
        event_options = dict(concurrency_id="viewer", concurrency_limit=1, show_progress="hidden")
        sample.change(select, [sample, show_mask, alpha, show_gt, focus], controlled, **event_options).then(
            reader.comparison, sample, comparison, show_progress="hidden")
        refresh_button.click(refresh, [sample, show_mask, alpha, show_gt, focus], controlled, **event_options)
        previous.click(previous_frame, visible_inputs, controlled, **event_options)
        following.click(next_frame, visible_inputs, controlled, **event_options)
        play_button.click(play, visible_inputs, controlled, **event_options)
        pause_button.click(lambda: (gr.Timer(active=False), False), outputs=[timer, playing], queue=False)
        jump_button.click(jump, [sample, jump_number, show_mask, alpha, show_gt, focus], controlled,
                          api_name="jump_frame", **event_options)
        position.release(jump, [sample, position, show_mask, alpha, show_gt, focus], controlled, **event_options)
        for component in [show_mask, alpha, show_gt, focus]:
            component.change(render, visible_inputs, rendered, **event_options)
        timer.tick(tick, [*visible_inputs, playing], controlled, trigger_mode="always_last", **event_options)
    return demo.queue(default_concurrency_limit=1, max_size=32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_app().launch(server_name="127.0.0.1", server_port=args.port, share=False, show_error=True,
                       allowed_paths=[str(ROOT / "outputs")], show_api=False)
