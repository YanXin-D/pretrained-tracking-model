"""Create synchronized comparison videos and time summaries from saved predictions."""
from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".envs/cutie/bin/python"
if Path(sys.prefix).resolve() != (ROOT / ".envs/cutie").resolve():
    os.execv(str(PYTHON), [str(PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])
sys.path.insert(0, str(ROOT))

import csv
from fractions import Fraction
import html
import json
from statistics import mean, median
import numpy as np
from PIL import Image
from src.data.video_data import cached_input
from src.utils.files import sample_ids, write_json, sha256
from src.visualization.render import MODEL_NAMES, overlay, labeled_panel, encode_rgb_video

MODELS = list(MODEL_NAMES)


def read_results(sample):
    result = {}
    for model in MODELS:
        path = ROOT / "outputs" / sample / model / "result.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record.get("status") == "complete":
                if any(sha256(ROOT / name) != digest for name, digest in record["provenance"]["source_hashes"].items()):
                    raise RuntimeError(f"Stale adapter result: {sample}/{model}")
                if sha256(ROOT / "data/videos" / f"{sample}.mp4") != record["provenance"]["video_sha256"]:
                    raise RuntimeError(f"Changed input video: {sample}")
                if sha256(ROOT / "data/annotations" / sample / "00000.png") != record["provenance"]["first_mask_sha256"]:
                    raise RuntimeError(f"Changed initial annotation: {sample}")
                result[model] = record
    return result


def comparisons(sample, records):
    if len(records) != 4:
        return
    directory = ROOT / "outputs" / sample
    metadata = cached_input(ROOT, sample)
    source_signature = {m: records[m]["result_video_sha256"] for m in MODELS}
    previous = directory / "comparison.json"
    if previous.exists():
        existing = json.loads(previous.read_text())
        path = directory / "comparison.mp4"
        if existing.get("sources") == source_signature and path.exists() and sha256(path) == existing.get("sha256"):
            return
    counts = {r["frame_count"] for r in records.values()}
    if counts != {metadata["frame_count"]}:
        raise RuntimeError("Models do not have the same frames")

    def grid(index):
        panels = []
        for model in MODELS:
            path = directory / model / "overlays" / f"{index:05d}.jpg"
            with Image.open(path) as image:
                rgb = np.array(image.convert("RGB"))
            if rgb.shape != (metadata["height"], metadata["width"], 3):
                raise RuntimeError("Comparison overlay dimensions differ")
            panels.append(labeled_panel(rgb, f"{MODEL_NAMES[model]} | frame {index}/{metadata['frame_count'] - 1}"))
        return np.concatenate([np.concatenate(panels[:2], axis=1), np.concatenate(panels[2:], axis=1)], axis=0)

    selected = metadata["frame_count"] // 2
    Image.fromarray(grid(selected)).save(directory / "comparison_preview.jpg", quality=95)
    with Image.open(Path(metadata["frame_dir"]) / "00000.jpg") as image:
        frame0 = np.array(image.convert("RGB"))
    with Image.open(metadata["annotation"]) as image:
        gt = np.array(image)
    Image.fromarray(labeled_panel(overlay(frame0, gt, color=(50, 255, 100)), "Manual GT | frame 0")).save(directory / "gt_preview.jpg", quality=95)
    path = directory / "comparison.mp4"
    count = encode_rgb_video(path, (grid(i) for i in range(metadata["frame_count"])),
                             Fraction(metadata["fps_numerator"], metadata["fps_denominator"]),
                             (metadata["width"] * 2, metadata["height"] * 2))
    write_json(previous, {"status": "complete", "sources": source_signature, "frames": count,
                          "sha256": sha256(path), "frame_alignment": "same zero-based index in all four panels"})
    print(f"COMPARISON {sample}: {count} synchronized frames", flush=True)


def main():
    samples = sample_ids(ROOT)
    all_records, rows = {}, []
    summary = {"scope": "Current valid single-pass results; no accuracy/FPS metrics",
               "timing_definition": "tracking_s includes official preprocessing + first-mask initialization + propagation + CPU mask conversion; CUDA synchronized; excludes model load and output encoding",
               "loading_definition": "Load once per unique model session; never sum duplicated per-sample session load values",
               "models": {}, "expected_samples": len(samples), "failures": []}
    for sample in samples:
        records = read_results(sample)
        all_records[sample] = records
        for model in MODELS:
            if model not in records:
                summary["failures"].append({"sample": sample, "model": model})
                continue
            record = records[model]
            t = record["timings"]
            rows.append({"sample_id": sample, "model": model, "frame_count": record["frame_count"],
                         "session_id": record["session_id"],
                         **{key: t[key] for key in ["model_session_load_s", "initialization_s", "propagation_s", "tracking_s",
                                                   "mask_save_s", "visual_export_s", "sample_total_s"]},
                         "empty_mask_frames": ";".join(map(str, record["empty_mask_frames"]))})
        comparisons(sample, records)
    for model in MODELS:
        selected = [r for r in rows if r["model"] == model]
        if not selected:
            continue
        sessions = {r["session_id"]: r["model_session_load_s"] for r in selected}
        summary["models"][model] = {"samples": len(selected), "frames": sum(r["frame_count"] for r in selected),
            "tracking_total_s": sum(r["tracking_s"] for r in selected),
            "initialization_total_s": sum(r["initialization_s"] for r in selected),
            "propagation_total_s": sum(r["propagation_s"] for r in selected),
            "tracking_mean_s": mean(r["tracking_s"] for r in selected),
            "tracking_median_s": median(r["tracking_s"] for r in selected),
            "model_load_total_s": sum(sessions.values()), "model_sessions": sessions,
            "output_save_and_export_total_s": sum(r["mask_save_s"] + r["visual_export_s"] for r in selected),
            "empty_prediction_samples": [r["sample_id"] for r in selected if r["empty_mask_frames"]]}
    runs = []
    for path in sorted((ROOT / "logs/inference").glob("*/run.json")):
        run = json.loads(path.read_text())
        if len(run.get("samples", [])) == len(samples) and set(run.get("models", [])) == set(MODELS):
            runs.append({"run_id": run["run_id"], "status": run["status"], "total_wall_s": run.get("total_wall_s"),
                         "preflight_and_cache_s": run.get("preflight_and_cache_s"), "model_sessions": run.get("model_sessions")})
    summary.update(completed_results=len(rows), expected_results=len(samples) * 4,
                   complete=len(rows) == len(samples) * 4, full_batch_runs=runs)
    output = ROOT / "outputs"
    with (output / "timings.csv").open("w", newline="") as stream:
        fields = ["sample_id", "model", "frame_count", "session_id", "model_session_load_s", "initialization_s",
                  "propagation_s", "tracking_s", "mask_save_s", "visual_export_s", "sample_total_s", "empty_mask_frames"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "timing_summary.json", summary)
    markdown = ["# 真实超声视频推理结果", "", f"完成：{len(rows)}/{len(samples) * 4} 组结果。每个模型使用独立人工首帧 Mask 初始化。", "",
                "追踪时间为 CUDA 同步的墙钟时间，含官方输入处理、初始化、传播与 CPU Mask 转换，不含权重加载和导出。",
                "权重加载按唯一模型会话计一次；所有模型在 GPU 1 顺序运行，未计算准确率指标或 FPS。", "",
                "| 模型 | 样本 | 追踪总时间（秒） | 平均每样本（秒） | 加载合计（秒） | 保存与导出合计（秒） |",
                "|---|---:|---:|---:|---:|---:|"]
    table_rows = []
    for model, value in summary["models"].items():
        markdown.append(f"| {MODEL_NAMES[model]} | {value['samples']} | {value['tracking_total_s']:.3f} | {value['tracking_mean_s']:.3f} | {value['model_load_total_s']:.3f} | {value['output_save_and_export_total_s']:.3f} |")
        table_rows.append(f"<tr><td>{MODEL_NAMES[model]}</td><td>{value['samples']}</td><td>{value['tracking_total_s']:.3f}</td><td>{value['tracking_mean_s']:.3f}</td><td>{value['model_load_total_s']:.3f}</td></tr>")
    markdown += ["", "## 逐样本结果", "", "| 样本 | 四宫格视频 | 对比预览 | 首帧 GT |", "|---|---|---|---|"]
    cards = []
    for sample, records in all_records.items():
        safe = html.escape(sample)
        timing_rows = []
        for model in MODELS:
            if model in records:
                record = records[model]
                t = record["timings"]
                timing_rows.append(f"<tr><td><a href='{safe}/{model}/result.mp4'>{MODEL_NAMES[model]}</a></td><td>{t['initialization_s']:.3f}</td><td>{t['propagation_s']:.3f}</td><td>{t['tracking_s']:.3f}</td><td>{t['sample_total_s']:.3f}</td><td>{len(record['empty_mask_frames'])}</td></tr>")
            else:
                timing_rows.append(f"<tr><td>{MODEL_NAMES[model]}</td><td colspan='5'>尚未成功推理</td></tr>")
        if len(records) == 4:
            markdown.append(f"| {sample} | [播放]({sample}/comparison.mp4) | [预览]({sample}/comparison_preview.jpg) | [GT]({sample}/gt_preview.jpg) |")
            media = f"<video controls preload='none' poster='{safe}/comparison_preview.jpg' src='{safe}/comparison.mp4'></video><p><a href='{safe}/comparison.mp4'>下载四宫格视频</a> · <a href='{safe}/gt_preview.jpg'>查看首帧人工 GT</a></p>"
        else:
            media = "<p>部分模型尚未成功推理，完整四宫格待生成。</p>"
        cards.append(f"<section id='{safe}'><h2>{safe}</h2>{media}<table><thead><tr><th>模型 / 单独视频</th><th>初始化秒</th><th>传播秒</th><th>追踪秒</th><th>样本总处理秒</th><th>空 Mask 帧数</th></tr></thead><tbody>{''.join(timing_rows)}</tbody></table></section>")
    markdown += ["", "## 阅读说明", "", "- 空 Mask 只表示该帧没有预测前景，需人工检查；不使用后续帧 GT 判断准确率。",
                 "- 比较各模型原生配置下的实际处理时间；输入分辨率、精度及首次冷启动会影响时间，详见各结果 settings 与 timings.json。",
                 "- 单样本的 model_session_load_s 是其所在会话的共享加载时间；请按 session_id 去重。",
                 "- 输入统一为从原视频提取的高质量 JPEG 缓存；保留 5 帧/秒与原尺寸，所有原始数据不变。",
                 "- 完整逐样本秒数见 [timings.csv](timings.csv)，加载会话及批次墙钟时间见 [timing_summary.json](timing_summary.json)。"]
    (output / "REPORT.md").write_text("\n".join(markdown) + "\n")
    page = """<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>肝脏超声追踪结果</title><style>body{font:16px/1.65 system-ui,sans-serif;background:#f4f6fa;color:#162236;max-width:1100px;margin:auto;padding:24px}h1{margin-bottom:8px}section,.summary{background:white;padding:22px;border-radius:12px;margin:24px 0;box-shadow:0 2px 12px #1622360c}video{width:100%;max-height:78vh;background:#111;border-radius:8px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{padding:9px;text-align:left;border-bottom:1px solid #e7ecf2}a{color:#245cc7}nav a{display:inline-block;margin:4px 10px 4px 0}small{color:#526176}</style><h1>肝脏超声病灶追踪对比</h1>"""
    page += f"<p>{len(samples)} 个病灶样本 · {len(rows)}/{len(samples) * 4} 组推理结果 · 四宫格严格同帧 · 5 帧/秒</p><p><a href='timings.csv'>下载逐样本时间 CSV</a> · <a href='timing_summary.json'>时间汇总 JSON</a></p>"
    page += "<div class='summary'><h2>推理时间汇总</h2><table><tr><th>模型</th><th>样本数</th><th>追踪合计秒</th><th>平均每样本秒</th><th>会话加载合计秒</th></tr>" + "".join(table_rows) + "</table><p><small>追踪耗时已同步 CUDA，不含权重加载与结果导出。首次调用含冷启动；不同模型保留原生分辨率与精度。未计算分割准确率或 FPS。</small></p></div>"
    page += "<nav>" + "".join(f"<a href='#{html.escape(s)}'>{html.escape(s)}</a>" for s in samples) + "</nav>" + "".join(cards) + "</html>"
    (output / "index.html").write_text(page)
    print(json.dumps(summary["models"], indent=2))
    print(f"REPORT: {output / 'index.html'}")


if __name__ == "__main__":
    main()
