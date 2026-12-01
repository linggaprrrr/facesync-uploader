"""Compare buffalo_l (current) with buffalo_m and buffalo_s on THIS machine's CPU.

buffalo_m = lighter detector, SAME recognition model as buffalo_l.
buffalo_s = lighter detector + MobileFaceNet (needs every vector re-made).

Answers four questions before switching models:
  1. speed      — ms per photo, photos per second
  2. detection  — photos where the lighter model finds fewer faces
  3. matching   — does each selfie still find the same photos?
  4. old vectors — can buffalo_m selfies search the existing buffalo_l vectors?

    python bench_face_models.py --photos D:\\bench\\photos --selfies D:\\bench\\selfies

--photos : ~50 real event photos, include group shots with small/far faces
--selfies: a few kiosk-style selfies of people who appear in those photos
Matching uses the kiosk's default similarity threshold (0.55); --threshold to change.
Read-only: touches nothing but the two folders. Models download on first run.
"""
import argparse
import os
import statistics
import sys
import time

import cv2
import numpy as np

MODELS = ("buffalo_l", "buffalo_m", "buffalo_s")
BASE = MODELS[0]  # current production model
EXTS = (".jpg", ".jpeg", ".png")


def load(path):
    # Same decode as the uploader: half size when that still leaves >=2000px.
    img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
    if img is None or max(img.shape[:2]) < 2000:
        img = cv2.imread(path)
    return img


def unit(v):
    n = np.linalg.norm(v)
    return v / n if n else v


def run_model(name, photos, selfies, use_gpu):
    from insightface.app import FaceAnalysis
    providers = (["CUDAExecutionProvider"] if use_gpu else []) + ["CPUExecutionProvider"]
    app = FaceAnalysis(name=name, providers=providers, allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=0 if use_gpu else -1, det_size=(640, 640))
    app.get(load(photos[0]))  # warm-up, not timed

    times, faces = [], {}
    for p in photos:
        t0 = time.perf_counter()  # decode timed too: it is part of the real per-photo cost
        found = app.get(load(p))
        times.append((time.perf_counter() - t0) * 1000)
        faces[p] = [unit(f.embedding) for f in found]

    probes = {}
    for s in selfies:
        found = app.get(load(s))
        if found:  # kiosk keeps the largest face
            big = max(found, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            probes[s] = unit(big.embedding)
    return times, faces, probes


def matches(probe, faces, threshold):
    """Photos with any face at cosine similarity >= threshold."""
    return {p for p, embs in faces.items() if any(float(e @ probe) >= threshold for e in embs)}


def best_scores(probe, faces, n=5):
    scores = sorted((max((float(e @ probe) for e in embs), default=0.0) for embs in faces.values()), reverse=True)
    return " ".join(f"{s:.2f}" for s in scores[:n])


def listdir(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(EXTS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", required=True)
    ap.add_argument("--selfies", required=True)
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--gpu", action="store_true", help="allow CUDA (default: CPU only, like the target PC)")
    a = ap.parse_args()
    photos, selfies = listdir(a.photos), listdir(a.selfies)
    if not photos or not selfies:
        sys.exit("Butuh foto di --photos dan selfie di --selfies (jpg/png).")
    print(f"{len(photos)} foto, {len(selfies)} selfie, {'GPU' if a.gpu else 'CPU saja'}\n")

    res = {m: run_model(m, photos, selfies, a.gpu) for m in MODELS}

    print("== 1. KECEPATAN (per foto, termasuk deteksi + embedding) ==")
    for m, (times, _, _) in res.items():
        t = sorted(times)
        print(f"{m:10} rata2 {statistics.mean(t):7.0f} ms | median {statistics.median(t):7.0f} ms | "
              f"p95 {t[int(len(t) * .95) - 1]:7.0f} ms | {1000 / statistics.mean(t):5.2f} foto/detik")

    base_f, base_p = res[BASE][1], res[BASE][2]

    print("\n== 2. DETEKSI WAJAH (dibanding buffalo_l) ==")
    print("total wajah: " + ", ".join(f"{m} {sum(map(len, res[m][1].values()))}" for m in MODELS))
    for m in MODELS[1:]:
        fm = res[m][1]
        fewer = [(p, len(base_f[p]), len(fm[p])) for p in photos if len(fm[p]) < len(base_f[p])]
        print(f"{m}: LEBIH SEDIKIT wajah di {len(fewer)} dari {len(photos)} foto")
        for p, nl, nm in fewer[:10]:
            print(f"  {os.path.basename(p)}: {nl} -> {nm}")

    print(f"\n== 3. PENCOCOKAN SELFIE (threshold {a.threshold}, dibanding buffalo_l) ==")
    for m in MODELS[1:]:
        compare(m, res[m][2], res[m][1], base_p, base_f, selfies, a.threshold)

    # buffalo_m shares buffalo_l's recognition model (w600k_r50). If its selfie
    # embedding still finds the same photos among buffalo_l's photo embeddings,
    # the 440k vectors already in Milvus stay valid — no re-embedding.
    print("\n== 4. VEKTOR LAMA: selfie buffalo_m vs foto buffalo_l (yang sudah ada di Milvus) ==")
    compare("buffalo_m→l", res["buffalo_m"][2], base_f, base_p, base_f, selfies, a.threshold)
    print("Hilang ~0 berarti vektor lama tetap bisa dipakai dengan buffalo_m.")


def compare(label, probes, faces, base_p, base_f, selfies, threshold):
    """Per selfie: photos found by `label` vs buffalo_l, at the kiosk threshold."""
    lost = gained = total = 0
    print(f"[{label}]")
    for s in selfies:
        name = os.path.basename(s)
        if s not in base_p or s not in probes:
            print(f"  {name}: wajah tidak terdeteksi oleh {'buffalo_l' if s not in base_p else label}")
            continue
        ml, mm = matches(base_p[s], base_f, threshold), matches(probes[s], faces, threshold)
        total += len(ml)
        lost += len(ml - mm)
        gained += len(mm - ml)
        print(f"  {name}: buffalo_l {len(ml)} foto, {label} {len(mm)} foto | "
              f"hilang {len(ml - mm)}, tambahan {len(mm - ml)}")
        print(f"      skor tertinggi  l: {best_scores(base_p[s], base_f)}   {label}: {best_scores(probes[s], faces)}")
    if total:
        print(f"  Ringkasan {label}: dari {total} foto buffalo_l, hilang {lost} ({lost / total:.0%}), "
              f"tambahan {gained}. 'tambahan' = foto benar yang terlewat buffalo_l, atau salah cocok.")

if __name__ == "__main__":
    main()
