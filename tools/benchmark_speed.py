"""Speed and efficiency of every detector / classifier in the comparison.

Per component (models as evaluated on the shared split):
  params_M, weights_MB      model size (classical: codebook + SVM)
  gpu_ms_bs1                median latency, one image, GPU, fp16 autocast
  gpu_img_s_bs32            throughput at batch 32 (GPU)
  gpu_peak_MB_bs32          peak allocated GPU memory at batch 32
  cpu_ms_bs1                median latency, one image, CPU (fp32, CPU_THREADS threads)
Deep-model timings are the forward pass on an already-preprocessed tensor
(including host->device copy), with test-time horizontal-flip averaging where
the evaluated model uses it (ViT probe / fine-tunes: 2 passes). Ensembles count
all members. Classical features and the Haar detector run on one CPU core per
image (Haar numbers come from its own pipeline's inference.json, 4 worker
processes); their image read is included.

End-to-end pipelines (fully automatic, from the original JPEG on disk): read
photo -> YOLO11s deer detector -> top box crop (+10%, letterboxed) -> classifier,
timed per image over test photos, on GPU and on CPU.

Run on an otherwise idle machine. Usage: python tools/benchmark_speed.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deep_learning"))
sys.path.insert(0, str(ROOT / "baselines" / "classical_classification"))

from deer_classifier import (DEFAULT_DATA_DIR, FINAL, MAX_SIDE,  # noqa: E402
                             _letterbox_square, photos_dir)

OUT = ROOT / "output"
CPU_THREADS = 8          # physical cores of the benchmark CPU
N_GPU, N_CPU, N_E2E_GPU, N_E2E_CPU = 50, 10, 200, 30


def hw() -> str:
    import platform

    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                if l.startswith("model name")), platform.processor())
    return f"{torch.cuda.get_device_name(0)} / {cpu}"


def mb(paths) -> float:
    return round(sum(Path(p).stat().st_size for p in paths) / 1e6, 1)


def n_params(mods) -> float:
    return round(sum(p.numel() for m in mods for p in m.parameters()) / 1e6, 2)


def gpu_sync():
    torch.cuda.synchronize()


def time_fn(fn, n, warm, cuda):
    for _ in range(warm):
        fn()
    if cuda:
        gpu_sync()
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        if cuda:
            gpu_sync()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def bench_torch(name, stage, members, note="", flip=False, weights=()):
    """members: list of (module, input resolution (h, w)); forward = all members."""
    def run(device, bs, half):
        xs = [torch.rand(bs, 3, *hw_) for _, hw_ in members]

        def fn():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                                 enabled=half):
                for (m, _), x in zip(members, xs):
                    x = x.to(device, non_blocking=True)
                    y = m(x)
                    if flip:
                        y = m(torch.flip(x, dims=[3]))
                    y = y[0] if isinstance(y, (tuple, list)) else y
                    y.float().cpu()
        return fn

    for m, _ in members:
        m.cuda().eval()
    gpu1 = time_fn(run("cuda", 1, True), N_GPU, 10, True)
    torch.cuda.reset_peak_memory_stats()
    t32 = time_fn(run("cuda", 32, True), 10, 3, True)
    peak = torch.cuda.max_memory_allocated() / 1e6
    for m, _ in members:
        m.cpu().float()
    torch.cuda.empty_cache()
    cpu1 = time_fn(run("cpu", 1, False), N_CPU, 2, False)
    row = {"component": name, "stage": stage, "params_M": n_params([m for m, _ in members]),
           "weights_MB": mb(weights) if weights else None,
           "gpu_ms_bs1": round(gpu1 * 1e3, 1), "gpu_img_s_bs32": round(32 / t32, 1),
           "gpu_peak_MB_bs32": round(peak), "cpu_ms_bs1": round(cpu1 * 1e3, 1),
           "note": note}
    print(json.dumps(row), flush=True)
    return row


def yolo_module(path):
    from ultralytics import YOLO

    m = YOLO(str(path)).model.float()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def components() -> list:
    import torchvision

    from vit_compare import BACKBONES, build_backbone, load_finetuned

    rows = []
    det_w = OUT / "runs" / "det_yolo11s_deer" / "weights" / "best.pt"
    rows.append(bench_torch("YOLO11s deer detector", "detector",
                            [(yolo_module(det_w), (480, 640))], "640x480 input, raw forward (NMS excluded)",
                            weights=[det_w]))
    haar = json.loads((OUT / "team/detection/tune/final/neg128+side640+c0.1/inference.json").read_text())
    rows.append({"component": "Haar + linear SVM detector (tuned)", "stage": "detector",
                 "params_M": None,
                 "weights_MB": mb([OUT / "team/detection/tune/final/neg128+side640+c0.1/model.joblib"]),
                 "cpu_ms_bs1": round(haar["mean_seconds"] * 1e3, 1),
                 "note": f"1 CPU core/image incl. image read; {haar['evaluated_images'] / haar['wall_seconds']:.1f} img/s with 4 processes"})

    ws = {t: [OUT / "runs" / r / "weights" / "best.pt" for r in FINAL[t]] for t in FINAL}
    res = {"age": 224, "antler": 320}
    members = [(yolo_module(w), (res[t], res[t])) for t in ws for w in ws[t]]
    rows.append(bench_torch("YOLO11-cls ensembles (3x m-224 age + 3x s-320 antler)", "classifier",
                            members, "6 models", weights=ws["age"] + ws["antler"]))
    rows.append(bench_torch("YOLO11-cls single pair (1x age + 1x antler)", "classifier",
                            [members[0], members[3]], "seed-0 models only",
                            weights=[ws["age"][0], ws["antler"][0]]))

    age_ckpt = OUT / "team/age_shared_s42/age_resnet18_crop.pt"
    ant_ckpt = OUT / "team/antler_shared_s42/resnet18_gt_crop_antler/best.pt"
    r_age = torchvision.models.resnet18(num_classes=2)
    r_ant = torchvision.models.resnet18(num_classes=1)
    rows.append(bench_torch("ResNet18 pair (age + antler)", "classifier",
                            [(r_age, (224, 224)), (r_ant, (224, 224))], "2 models, 224 px",
                            weights=[p for p in (age_ckpt, ant_ckpt) if p.exists()]))

    bb, *_ = build_backbone("dinov2_b448")
    rows.append(bench_torch("DINOv2-B/448 frozen + logistic probe", "classifier",
                            [(bb, (448, 448))], "flip TTA (2 passes); probe head negligible",
                            flip=True))
    rows[-1]["weights_MB"] = round(rows[-1]["params_M"] * 4, 1)  # fp32 backbone
    del bb
    for tag, label in (("comp_dinov2_b448_s0", "DINOv2-B/448 fine-tuned"),
                       ("comp_eva02_b448_s0", "EVA-02-B/448 fine-tuned")):
        m, _, _ = load_finetuned(OUT, tag)
        rows.append(bench_torch(label, "classifier", [(m, (448, 448))],
                                "flip TTA (2 passes); one seed",
                                flip=True, weights=[OUT / "vit/checkpoints" / f"{tag}.pt"]))
        del m
    rows.append(classical_row())
    return rows


def classical_row() -> dict:
    """Dense RootSIFT BoVW + Canny features + linear SVM, one image, one core."""
    import pickle

    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    import cv2

    from classical_compare import _encode, build_features, comp_labels

    cv2.setNumThreads(1)

    test = pd.read_csv(OUT / "test.csv")
    centers = np.load(OUT / "classical" / "crop" / "codebook.npy")
    files = [str(OUT / "images" / "crop" / f) for f in test.filename[:N_GPU]]
    sel = pd.read_csv(OUT / "experiments" / "classical.csv").query(
        "variant == 'crop' and features == 'sift+canny'").iloc[0]
    tr = build_features(OUT, "crop", 4)["train"]
    W = make_pipeline(StandardScaler(), LinearSVC(
        C=float(sel.C), class_weight=None if sel.class_weight == "none" else sel.class_weight,
        max_iter=20000)).fit(np.hstack(tr), comp_labels(pd.read_csv(OUT / "train.csv")))
    ts = []
    for f in files:
        t = time.perf_counter()
        b, c = _encode((f, centers))
        W.predict(np.hstack([b, c])[None])
        ts.append(time.perf_counter() - t)
    size = (centers.nbytes + len(pickle.dumps(W))) / 1e6
    row = {"component": "Dense SIFT + Canny + linear SVM (classical)", "stage": "classifier",
           "params_M": round((centers.size + W[-1].coef_.size) / 1e6, 3),
           "weights_MB": round(size, 2), "cpu_ms_bs1": round(float(np.median(ts)) * 1e3, 1),
           "note": "1 CPU core incl. image read; 256x256 grayscale"}
    print(json.dumps(row), flush=True)
    return row


def end_to_end() -> list:
    """Original JPEG -> YOLO11s box -> crop -> classifier, per image."""
    from PIL import Image
    from ultralytics import YOLO

    from vit_compare import (build_backbone, comp_labels as cl, eval_transform,
                             make_probe, split_table, stacked_features)

    test = pd.read_csv(OUT / "test.csv")
    src = photos_dir(DEFAULT_DATA_DIR)
    det = YOLO(str(OUT / "runs/det_yolo11s_deer/weights/best.pt"))
    ws = {t: [OUT / "runs" / r / "weights" / "best.pt" for r in FINAL[t]] for t in FINAL}
    cls = {t: [YOLO(str(w)) for w in ws[t]] for t in ws}
    res = {"age": 224, "antler": 320}

    row3 = pd.read_csv(OUT / "experiments" / "vit_probe3.csv").query("spec == 'dinov2_b448'").iloc[0]
    X = stacked_features("dinov2_b448", OUT, 32, 4, ["train"])
    probe = make_probe(float(row3.C), None if row3.class_weight == "none" else row3.class_weight
                       ).fit(X["train"], cl(split_table(OUT, "train")))
    bb, mean, std, r = build_backbone("dinov2_b448")
    tf = eval_transform(r, mean, std)

    def crop(im, device):
        W = 640
        small = im.resize((W, round(im.size[1] * W / im.size[0])), Image.BICUBIC)
        b = det.predict(small, imgsz=640, conf=0.001, device=device, verbose=False)[0].boxes
        if len(b):
            x1, y1, x2, y2 = b.xyxyn[int(b.conf.argmax())].tolist()
            w, h = x2 - x1, y2 - y1
            Wo, Ho = im.size
            im = im.crop((max(0, int((x1 - .1 * w) * Wo)), max(0, int((y1 - .1 * h) * Ho)),
                          min(Wo, int(round((x2 + .1 * w) * Wo))),
                          min(Ho, int(round((y2 + .1 * h) * Ho)))))
        im = _letterbox_square(im)
        return im.resize((MAX_SIDE, MAX_SIDE), Image.BICUBIC) if im.size[0] > MAX_SIDE else im

    def vit(im, device):
        x = tf(im)[None].to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=device == "cuda"):
            f = bb(x).float() + bb(torch.flip(x, dims=[3])).float()
        return probe.predict((f / 2).cpu().numpy())[0]

    def ens(im, device):
        out = []
        for t in ("age", "antler"):
            p = sum(m.predict(im, imgsz=res[t], device=device, verbose=False)[0].probs.data.cpu()
                    for m in cls[t])
            out.append(int(p.argmax()))
        return out

    rows = []
    for device, n in (("cuda", N_E2E_GPU), ("cpu", N_E2E_CPU)):
        if device == "cuda":
            bb.cuda().eval()
        else:
            bb.cpu().float()
        for name, clf in (("YOLO11s detector -> DINOv2-B/448 probe", vit),
                          ("YOLO11s detector -> YOLO11-cls ensembles", ens)):
            ts = []
            for i, f in enumerate(test.filename[:n + 3]):
                t = time.perf_counter()
                im = Image.open(src / f).convert("RGB")
                clf(crop(im, device), device)
                if i >= 3:  # warm-up
                    ts.append(time.perf_counter() - t)
            key = "gpu_ms_bs1" if device == "cuda" else "cpu_ms_bs1"
            row = {"component": name, "stage": "pipeline (from JPEG)", key: round(float(np.median(ts)) * 1e3, 1),
                   "note": f"median of {n} test photos; incl. JPEG decode, detection, crop"}
            print(json.dumps(row), flush=True)
            rows.append(row)
    df = pd.DataFrame(rows).groupby(["component", "stage"], sort=False).first().reset_index()
    df["note"] = "per photo incl. JPEG decode, detection, crop, classification"
    return df.to_dict("records")


def pair_predictions() -> None:
    """Test predictions of the seed-0 age + antler pair (accuracy of the cheaper
    non-ensemble configuration benchmarked above)."""
    from deer_classifier import predict_probs

    path = OUT / "predictions" / "yolo_cls_pair_s0_det-gt__test.csv"
    if path.exists():
        return
    test = pd.read_csv(OUT / "test.csv")
    files = [str(OUT / "images" / "crop" / f) for f in test.filename]
    na, pa = predict_probs([OUT / "runs" / FINAL["age"][0] / "weights" / "best.pt"], files, None)
    nn, pn = predict_probs([OUT / "runs" / FINAL["antler"][0] / "weights" / "best.pt"], files, None)
    pred = [f"{na[a].upper()}_{nn[b].upper()}" for a, b in zip(pa.argmax(1), pn.argmax(1))]
    pd.DataFrame({"filename": test.filename, "pred": pred}).to_csv(path, index=False)


def main() -> None:
    torch.set_num_threads(CPU_THREADS)
    torch.backends.cudnn.benchmark = True
    pair_predictions()
    rows = components() + end_to_end()
    df = pd.DataFrame(rows)
    df["hardware"] = hw()
    path = OUT / "experiments" / "speed.csv"
    df.to_csv(path, index=False)
    print(df.drop(columns="hardware").to_string(index=False))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
