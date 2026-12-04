"""Prepare CodecFake dataset for inference (jsonl + meta csv).

CodecFake (Xie et al. 2024) is a large ALM-deepfake dataset:
  data/partition*.parquet  columns: audio{dict: bytes,path}, audio_id, real_or_fake
  real_or_fake: R = real, Fxx = fake (F01..F19 etc.)
  ~248k samples total across 381 parquet files (651 rows each).
  NOTE: original audio is 24kHz FLAC -> resampled to 16kHz (required by
  Qwen2-Audio / Qwen2.5-Omni mel front-end; 24k would be misread as 3x longer).

This script:
  1. Fast phase: read parquet columns (audio path, real_or_fake) only, build index
  2. Balanced subsample to --max_samples (default 2000) for tractable eval
  3. Decode + resample selected FLAC bytes -> 16kHz wav cache
  4. Outputs add_llm/data/codecfake_audio.jsonl + codecfake_meta.csv
     (same format as ASVspoof/ITW so infer_eer.py works unchanged)

Usage:
  python add_llm/prep_codecfake.py --src codecfake \
      --max_samples 2000 --wav_dir add_llm/data/codecfake_wav
      --out_jsonl add_llm/data/codecfake_audio.jsonl --out_meta add_llm/data/codecfake_meta.csv
"""
import argparse
import csv
import glob
import io
import json
import os

import numpy as np
import pandas as pd
import soundfile as sf

QUESTION = "Is this audio real or fake?"
LABEL2ANS = {0: "Real.", 1: "Fake."}
TARGET_SR = 16000


def decode_and_resample(bytes_data: bytes, out_wav: str) -> bool:
    """Decode FLAC bytes, resample to 16k, write wav. Returns True on success."""
    try:
        data, sr = sf.read(io.BytesIO(bytes_data), dtype="float32")
        if sr != TARGET_SR:
            # linear-interp resample (lightweight; librosa optional if accuracy needed)
            n_out = int(len(data) * TARGET_SR / sr)
            x_old = np.linspace(0, 1, len(data), endpoint=False)
            x_new = np.linspace(0, 1, n_out, endpoint=False)
            data = np.interp(x_new, x_old, data).astype("float32")
            sr = TARGET_SR
        sf.write(out_wav, data, sr, subtype="PCM_16")
        return True
    except Exception as e:
        print(f"decode/resample fail: {e}")
        return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="codecfake")
    parser.add_argument("--wav_dir", default="add_llm/data/codecfake_wav")
    parser.add_argument("--max_samples", type=int, default=2000,
                        help="balanced subsample size; -1 = all (huge ~248k)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_jsonl", default="add_llm/data/codecfake_audio.jsonl")
    parser.add_argument("--out_meta", default="add_llm/data/codecfake_meta.csv")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, "data", "partition*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet in {args.src}/data")
    os.makedirs(args.wav_dir, exist_ok=True)
    rng = np.random.RandomState(args.seed)

    # ---- fast phase: index all samples by PATH (unique per row) ----
    print(f"scanning {len(files)} parquet files...")
    index = {"0": [], "1": []}  # key -> list of (path_stem, label)
    for f in files:
        df = pd.read_parquet(f, columns=["audio", "real_or_fake"])
        for apath, lbl in zip(df["audio"], df["real_or_fake"]):
            if not isinstance(apath, dict) or "path" not in apath:
                continue
            stem = os.path.splitext(apath["path"])[0]  # e.g. R_p225_002 / F03_p225_002
            key = "0" if str(lbl).strip() == "R" else "1"
            index[key].append((stem, f))
    print(f"indexed: real={len(index['0'])}, fake={len(index['1'])}")

    # ---- balanced subsample ----
    if args.max_samples > 0:
        n_half = args.max_samples // 2
        selected = []
        for key in ("0", "1"):
            pool = index[key]
            idx = rng.choice(len(pool), size=min(n_half, len(pool)), replace=False)
            selected += [pool[i] for i in idx]
        rng.shuffle(selected)
    else:
        selected = index["0"] + index["1"]
    print(f"selected {len(selected)} samples for eval")

    # ---- decode phase: only decode selected audio ----
    from collections import defaultdict
    sel_by_file = defaultdict(list)
    for stem, pf in selected:
        sel_by_file[pf].append(stem)

    rows = []
    n_skip = 0
    for pf, stems in sel_by_file.items():
        df = pd.read_parquet(pf)  # full columns, only needed rows
        stem_col = df["audio"].apply(lambda a: os.path.splitext(a["path"])[0] if isinstance(a, dict) else None)
        df = df[stem_col.isin(stems)]
        for _, row in df.iterrows():
            apath = row["audio"]
            lbl = str(row["real_or_fake"]).strip()
            key = 0 if lbl == "R" else 1
            stem = os.path.splitext(apath["path"])[0]
            wav_path = os.path.join(args.wav_dir, f"{stem}.wav")
            if not os.path.exists(wav_path):
                if "bytes" not in apath:
                    n_skip += 1
                    continue
                if not decode_and_resample(apath["bytes"], wav_path):
                    n_skip += 1
                    continue
            rows.append({"audio_id": stem, "path": wav_path, "key": key, "system_id": lbl})

    print(f"decoded {len(rows)} samples (skip {n_skip})")

    # ---- write outputs ----
    os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
    with open(args.out_jsonl, "w") as f:
        for r in rows:
            rec = {
                "messages": [
                    {"role": "user", "audio": r["path"], "content": QUESTION},
                    {"role": "assistant", "content": LABEL2ANS[r["key"]]},
                ]
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(args.out_meta, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["audio_file_name", "path", "key", "system_id"])
        for r in rows:
            w.writerow([r["audio_id"] + ".wav", r["path"], r["key"], r["system_id"]])

    n_real = sum(1 for r in rows if r["key"] == 0)
    n_fake = sum(1 for r in rows if r["key"] == 1)
    print(f"final: {len(rows)} (real={n_real}, fake={n_fake})")
    print(f"jsonl -> {args.out_jsonl}")
    print(f"meta  -> {args.out_meta}")


if __name__ == "__main__":
    main()
