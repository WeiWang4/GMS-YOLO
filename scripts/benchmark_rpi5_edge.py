#!/usr/bin/env python3
"""Standardized Raspberry Pi 5 Edge-Deployment Benchmark & Accuracy Verification Script.

Benchmark configuration and measurements:
  - Explicitly logs OS, device model, CPU governor, Python/PyTorch/Ultralytics/NCNN versions, and thread count.
  - Benchmarks stored test images sequentially (batch=1, imgsz=640) after warm-up iterations
    over multiple independent cycles, reporting mean ± SD for FPS and latency (end-to-end & pure inference).
  - Explicitly defines Peak RAM (process peak RSS in MiB), CPU utilization
    (both per-process 0-400% on 4-core Pi 5 and device-normalized 0-100%), and SoC temperature.
  - Verifies exported NCNN FP16 and PyTorch CPU accuracy (P, R, mAP50, mAP50-95) on the held-out test set.
"""
import argparse
import json
import os
import platform
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path

# Prefer bundled ultralytics next to this script if present
_SCRIPT_DIR = Path(__file__).resolve().parent
for candidate in (_SCRIPT_DIR.parent, _SCRIPT_DIR):
    if (candidate / "ultralytics").is_dir():
        sys.path.insert(0, str(candidate))
        break

import cv2
import numpy as np
import psutil
import torch


def read_cpu_temp_c():
    p = Path("/sys/class/thermal/thermal_zone0/temp")
    if p.exists():
        try:
            return float(p.read_text().strip()) / 1000.0
        except Exception:
            pass
    return None


def get_system_info():
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_ram_mb": round(psutil.virtual_memory().total / (1024 ** 2), 2),
        "cpu_governor": "unknown",
        "device_model": "unknown",
    }
    gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_path.exists():
        info["cpu_governor"] = gov_path.read_text().strip()
    model_path = Path("/proc/device-tree/model")
    if model_path.exists():
        info["device_model"] = model_path.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="ignore").strip()
    try:
        import ultralytics
        info["ultralytics"] = ultralytics.__version__
        info["ultralytics_path"] = str(Path(ultralytics.__file__).resolve())
    except Exception:
        info["ultralytics"] = "unknown"
    try:
        import ncnn
        info["ncnn_installed"] = True
        info["ncnn_version"] = getattr(ncnn, "__version__", "installed")
    except Exception:
        info["ncnn_installed"] = False
    return info


class ResourceSampler:
    """Samples process RSS (MiB), process CPU% (0-100%*N_cores), device-normalized CPU% (0-100%), and SoC temp."""
    def __init__(self, interval=0.1):
        self.interval = interval
        self.proc = psutil.Process(os.getpid())
        self.ncores = psutil.cpu_count(logical=True) or 4
        self._stop = threading.Event()
        self.rss_samples = []
        self.proc_cpu_samples = []
        self.sys_cpu_samples = []
        self.temp_samples = []

    def _run(self):
        self.proc.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None)
        while not self._stop.is_set():
            time.sleep(self.interval)
            rss_mb = self.proc.memory_info().rss / (1024 ** 2)
            p_cpu = self.proc.cpu_percent(interval=None)
            s_cpu = psutil.cpu_percent(interval=None)
            self.rss_samples.append(rss_mb)
            self.proc_cpu_samples.append(p_cpu)
            self.sys_cpu_samples.append(s_cpu)
            t = read_cpu_temp_c()
            if t is not None:
                self.temp_samples.append(t)

    def start(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2.0)
        return {
            "peak_rss_mb": round(max(self.rss_samples), 2) if self.rss_samples else 0.0,
            "mean_rss_mb": round(statistics.mean(self.rss_samples), 2) if self.rss_samples else 0.0,
            "mean_process_cpu_pct_raw": round(statistics.mean(self.proc_cpu_samples), 2) if self.proc_cpu_samples else 0.0,
            "mean_process_cpu_pct_normalized": round(statistics.mean(self.proc_cpu_samples) / self.ncores, 2) if self.proc_cpu_samples else 0.0,
            "mean_system_cpu_pct": round(statistics.mean(self.sys_cpu_samples), 2) if self.sys_cpu_samples else 0.0,
            "mean_temp_c": round(statistics.mean(self.temp_samples), 2) if self.temp_samples else None,
            "max_temp_c": round(max(self.temp_samples), 2) if self.temp_samples else None,
            "definition": {
                "peak_rss_mb": "Peak resident set size (RSS) of the benchmark Python process in MiB",
                "mean_process_cpu_pct_raw": f"Process CPU utilization summed across {self.ncores} cores (0-{100*self.ncores}%)",
                "mean_process_cpu_pct_normalized": "Process CPU utilization normalized to total device capacity (0-100%)",
                "mean_system_cpu_pct": "System-wide CPU utilization across all cores (0-100%)",
            },
        }


def get_dir_or_file_size_mb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / (1024 ** 2), 3)
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and f.suffix in {".bin", ".param", ".pt", ".onnx", ".yaml"})
    return round(total / (1024 ** 2), 3)


def benchmark_model(name: str, weight_path: Path, backend: str, test_images: list, data_yaml: Path,
                    imgsz: int, threads: int, warmup: int, cycles: int, out_dir: Path, verify_accuracy: bool):
    from ultralytics import YOLO

    torch.set_num_threads(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    try:
        import ncnn
        if hasattr(ncnn, "set_omp_num_threads"):
            ncnn.set_omp_num_threads(threads)
    except Exception:
        pass

    if backend == "ncnn_fp16":
        export_dir = out_dir / f"{name}_ncnn_model"
        if not (export_dir / "model.ncnn.param").exists():
            print(f"[{name}] Exporting to NCNN FP16 (imgsz={imgsz})...", flush=True)
            m = YOLO(str(weight_path))
            exported = Path(m.export(format="ncnn", imgsz=imgsz, half=True))
            if exported.resolve() != export_dir.resolve():
                if export_dir.exists():
                    shutil.rmtree(export_dir)
                shutil.move(str(exported), str(export_dir))
        load_target = export_dir
    elif backend == "pytorch_cpu":
        load_target = weight_path
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    model_size_mb = get_dir_or_file_size_mb(load_target)
    model = YOLO(str(load_target), task="detect")

    # Warm-up
    for i in range(warmup):
        img_p = str(test_images[i % len(test_images)])
        _ = model.predict(source=img_p, imgsz=imgsz, device="cpu", conf=0.25, iou=0.70, verbose=False)

    # Timed cycles over all stored test images sequentially
    cycle_fps = []
    cycle_latency_ms = []
    cycle_infer_ms = []
    cycle_pre_ms = []
    cycle_post_ms = []
    cycle_infer_fps = []

    sampler = ResourceSampler(interval=0.1)
    sampler.start()

    for c in range(cycles):
        t_start = time.perf_counter()
        pre_sum = 0.0
        infer_sum = 0.0
        post_sum = 0.0
        for img_p in test_images:
            res = model.predict(source=str(img_p), imgsz=imgsz, device="cpu", conf=0.25, iou=0.70, verbose=False)
            if res and hasattr(res[0], "speed"):
                sp = res[0].speed
                pre_sum += float(sp.get("preprocess", 0.0))
                infer_sum += float(sp.get("inference", 0.0))
                post_sum += float(sp.get("postprocess", 0.0))
        elapsed = time.perf_counter() - t_start
        n_imgs = len(test_images)
        fps = n_imgs / elapsed
        lat_ms = (elapsed * 1000.0) / n_imgs
        pre_ms = pre_sum / n_imgs
        inf_ms = infer_sum / n_imgs
        post_ms = post_sum / n_imgs
        inf_fps = 1000.0 / inf_ms if inf_ms > 0 else 0.0
        cycle_fps.append(fps)
        cycle_latency_ms.append(lat_ms)
        cycle_pre_ms.append(pre_ms)
        cycle_infer_ms.append(inf_ms)
        cycle_post_ms.append(post_ms)
        cycle_infer_fps.append(inf_fps)
        print(
            f"  [{name} | {backend} | cycle {c+1}/{cycles}] "
            f"E2E_FPS={fps:.2f} ({lat_ms:.2f} ms) | PureInfer_FPS={inf_fps:.2f} ({inf_ms:.2f} ms) "
            f"[pre={pre_ms:.2f}, post={post_ms:.2f}]",
            flush=True,
        )

    res_stats = sampler.stop()

    acc = None
    if verify_accuracy and data_yaml is not None and data_yaml.exists():
        print(f"  [{name} | {backend}] Verifying accuracy on held-out test set...", flush=True)
        val_out = model.val(data=str(data_yaml), split="test", imgsz=imgsz, batch=1, device="cpu", plots=False, verbose=False)
        acc = {k: round(float(v), 5) for k, v in val_out.results_dict.items()}
        print(
            f"  [{name} | {backend}] Accuracy: P={acc.get('metrics/precision(B)')}, "
            f"R={acc.get('metrics/recall(B)')}, mAP50={acc.get('metrics/mAP50(B)')}, "
            f"mAP50-95={acc.get('metrics/mAP50-95(B)')}",
            flush=True,
        )

    return {
        "model": name,
        "backend": backend,
        "artifact_path": str(load_target),
        "model_size_mb": model_size_mb,
        "imgsz": imgsz,
        "threads": threads,
        "num_test_images": len(test_images),
        "warmup_iters": warmup,
        "cycles": cycles,
        "per_cycle_fps": [round(x, 3) for x in cycle_fps],
        "per_cycle_latency_ms": [round(x, 3) for x in cycle_latency_ms],
        "per_cycle_pure_infer_ms": [round(x, 3) for x in cycle_infer_ms],
        "per_cycle_pure_infer_fps": [round(x, 3) for x in cycle_infer_fps],
        "fps_mean": round(statistics.mean(cycle_fps), 2),
        "fps_sd": round(statistics.stdev(cycle_fps), 2) if len(cycle_fps) > 1 else 0.0,
        "latency_ms_mean": round(statistics.mean(cycle_latency_ms), 2),
        "latency_ms_sd": round(statistics.stdev(cycle_latency_ms), 2) if len(cycle_latency_ms) > 1 else 0.0,
        "pure_infer_ms_mean": round(statistics.mean(cycle_infer_ms), 2),
        "pure_infer_ms_sd": round(statistics.stdev(cycle_infer_ms), 2) if len(cycle_infer_ms) > 1 else 0.0,
        "pure_infer_fps_mean": round(statistics.mean(cycle_infer_fps), 2),
        "pure_infer_fps_sd": round(statistics.stdev(cycle_infer_fps), 2) if len(cycle_infer_fps) > 1 else 0.0,
        "preprocess_ms_mean": round(statistics.mean(cycle_pre_ms), 2),
        "postprocess_ms_mean": round(statistics.mean(cycle_post_ms), 2),
        "resources": res_stats,
        "test_accuracy": acc,
    }


def main():
    parser = argparse.ArgumentParser(description="Standardized Raspberry Pi 5 edge benchmark")
    parser.add_argument("--models", nargs="+", required=True, help="Pairs of name=path/to/best.pt")
    parser.add_argument("--test-dir", type=Path, required=True, help="Directory of stored test images")
    parser.add_argument("--data", type=Path, default=None, help="Dataset data.yaml for accuracy verification")
    parser.add_argument("--backends", nargs="+", default=["ncnn_fp16", "pytorch_cpu"], choices=["ncnn_fp16", "pytorch_cpu"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--skip-acc", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("./rpi5_benchmark_results"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    test_images = sorted([p for p in args.test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    assert test_images, f"No images found in {args.test_dir}"

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system_info": get_system_info(),
        "benchmarks": [],
    }
    print("System Info:", json.dumps(report["system_info"], indent=2), flush=True)

    for item in args.models:
        name, path_str = item.split("=", 1)
        wpath = Path(path_str)
        assert wpath.is_file(), f"Missing weight file: {wpath}"
        for backend in args.backends:
            res = benchmark_model(
                name=name,
                weight_path=wpath,
                backend=backend,
                test_images=test_images,
                data_yaml=args.data,
                imgsz=args.imgsz,
                threads=args.threads,
                warmup=args.warmup,
                cycles=args.cycles,
                out_dir=args.out,
                verify_accuracy=(not args.skip_acc),
            )
            report["benchmarks"].append(res)
            (args.out / "rpi5_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Raspberry Pi 5 Edge Benchmark Summary\n",
        f"- Device: `{report['system_info']['device_model']}` | OS: `{report['system_info']['platform']}`",
        f"- Governor: `{report['system_info']['cpu_governor']}` | Threads: `{args.threads}` | Test images: `{len(test_images)}` × `{args.cycles}` cycles\n",
        "| Model | Backend | Size (MB) | E2E FPS (mean ± SD) | E2E Lat (ms) | Pure Infer (ms) | Peak RSS (MB) | Norm CPU (%) | Raw CPU (%) | Max Temp (°C) | Test mAP50 | Test mAP50-95 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in report["benchmarks"]:
        acc = b["test_accuracy"] or {}
        m50 = f"{acc['metrics/mAP50(B)']*100:.2f}" if "metrics/mAP50(B)" in acc else "—"
        m95 = f"{acc['metrics/mAP50-95(B)']*100:.2f}" if "metrics/mAP50-95(B)" in acc else "—"
        tmp = f"{b['resources']['max_temp_c']:.1f}" if b["resources"].get("max_temp_c") is not None else "—"
        lines.append(
            f"| {b['model']} | {b['backend']} | {b['model_size_mb']:.2f} | "
            f"{b['fps_mean']:.2f} ± {b['fps_sd']:.2f} | {b['latency_ms_mean']:.2f} ± {b['latency_ms_sd']:.2f} | "
            f"{b['pure_infer_ms_mean']:.2f} ± {b['pure_infer_ms_sd']:.2f} | "
            f"{b['resources']['peak_rss_mb']:.2f} | {b['resources']['mean_process_cpu_pct_normalized']:.2f} | "
            f"{b['resources']['mean_process_cpu_pct_raw']:.1f} | {tmp} | {m50} | {m95} |"
        )
    (args.out / "rpi5_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved complete report to {args.out / 'rpi5_report.json'} and {args.out / 'rpi5_summary.md'}", flush=True)


if __name__ == "__main__":
    main()
