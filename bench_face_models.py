"""Compare buffalo_l (current) with buffalo_s on THIS machine's CPU.

Answers three questions before switching models:
  1. speed      — ms per photo, photos per second
  2. detection  — faces found per photo; photos where buffalo_s finds fewer
  3. matching   — does each selfie still find the same photos?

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

MODELS = ("buffalo_l", "buffalo_s")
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

    print("\n== 2. DETEKSI WAJAH ==")
    fl, fs = res["buffalo_l"][1], res["buffalo_s"][1]
    print(f"total wajah: buffalo_l {sum(map(len, fl.values()))}, buffalo_s {sum(map(len, fs.values()))}")
    fewer = [(p, len(fl[p]), len(fs[p])) for p in photos if len(fs[p]) < len(fl[p])]
    print(f"foto di mana buffalo_s menemukan LEBIH SEDIKIT wajah: {len(fewer)} dari {len(photos)}")
    for p, nl, ns in fewer[:15]:
        print(f"  {os.path.basename(p)}: {nl} -> {ns}")

    print(f"\n== 3. PENCOCOKAN SELFIE (threshold {a.threshold}) ==")
    pl, ps = res["buffalo_l"][2], res["buffalo_s"][2]
    lost = gained = total_l = 0
    for s in selfies:
        name = os.path.basename(s)
        if s not in pl or s not in ps:
            print(f"  {name}: wajah tidak terdeteksi oleh {'buffalo_l' if s not in pl else 'buffalo_s'}")
            continue
        ml, ms = matches(pl[s], fl, a.threshold), matches(ps[s], fs, a.threshold)
        total_l += len(ml)
        lost += len(ml - ms)
        gained += len(ms - ml)
        print(f"  {name}: buffalo_l {len(ml)} foto, buffalo_s {len(ms)} foto | "
              f"hilang {len(ml - ms)}, tambahan {len(ms - ml)}")
        print(f"      skor tertinggi  l: {best_scores(pl[s], fl)}   s: {best_scores(ps[s], fs)}")
    if total_l:
        print(f"\nRingkasan: dari {total_l} foto yang ditemukan buffalo_l, buffalo_s kehilangan {lost} "
              f"({lost / total_l:.0%}) dan menambah {gained} yang tidak ditemukan buffalo_l.")
    print("'tambahan' bisa berarti foto benar yang terlewat buffalo_l, atau salah cocok — cek fotonya.")


if __name__ == "__main__":
    main()
