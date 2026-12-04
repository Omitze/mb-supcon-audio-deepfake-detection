"""Prepare ASVspoof 2019 LA data for ALLM4ADD-style SFT.

Reads HF parquet (ASVspoof2019_LA/data/{split}-*.parquet), decodes embedded
wav bytes to disk, and writes:
  - {split}_audio.jsonl   : ALLM4ADD chat format (audio path + Q/A)
  - {split}_meta.csv      : audio_file_name, path, key (label), system_id

Usage:
  python prep_data.py --split train|validation|test
"""
import argparse
import csv
import json
import os

import pandas as pd
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="ASVspoof2019_LA/data")
    parser.add_argument("--out_dir", default="add_llm/data")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    args = parser.parse_args()

    os.makedirs(os.path.join(args.out_dir, "wav", args.split), exist_ok=True)

    parquet = os.path.join(args.data_dir, f"{args.split}-00000-of-00001.parquet")
    df = pd.read_parquet(parquet)

    jsonl_path = os.path.join(args.out_dir, f"{args.split}_audio.jsonl")
    csv_path = os.path.join(args.out_dir, f"{args.split}_meta.csv")

    with open(jsonl_path, "w") as f_json, open(csv_path, "w", newline="") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["audio_file_name", "path", "key", "system_id"])
        for _, row in df.iterrows():
            name = row["audio_file_name"]            # e.g. LA_T_1138215
            wav_path = os.path.join(args.out_dir, "wav", args.split, f"{name}.wav")
            if not os.path.exists(wav_path):
                audio = row["audio"]
                data, sr = sf.read(__import__("io").BytesIO(audio["bytes"]))
                sf.write(wav_path, data, sr)
            label = "Real." if row["key"] == 0 else "Fake."
            record = {
                "messages": [
                    {"role": "user", "audio": os.path.abspath(wav_path),
                     "content": "Is this audio real or fake?"},
                    {"role": "assistant", "content": label},
                ]
            }
            f_json.write(json.dumps(record, ensure_ascii=False) + "\n")
            writer.writerow([name, os.path.abspath(wav_path), row["key"], row["system_id"]])

    n = len(df)
    print(f"[{args.split}] {n} samples -> {jsonl_path}, {csv_path}")


if __name__ == "__main__":
    main()
