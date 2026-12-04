"""Prepare In-the-Wild dataset for inference (jsonl + meta csv).

In-the-Wild (Müller et al. 2022) ships as:
  release_in_the_wild/<id>.wav  (16kHz mono float32, numeric filenames)
  release_in_the_wild/meta.csv  (file,speaker,label ; label ∈ {bona-fide, spoof})

Outputs (same format as ASVspoof prep_data.py so infer_eer.py works unchanged):
  add_llm/data/itw_audio.jsonl  -> {"messages":[{"role":"user","audio":..., "content":"Is this audio real or fake?"},{"role":"assistant","content":"Fake."}]}
  add_llm/data/itw_meta.csv     -> audio_file_name,path,key,system_id  (key: 0=real, 1=fake)

Usage:
  python add_llm/prep_itw.py --src add_llm/data/itw/release_in_the_wild \
      --out_jsonl add_llm/data/itw_audio.jsonl --out_meta add_llm/data/itw_meta.csv
"""
import argparse
import csv
import json
import os

QUESTION = "Is this audio real or fake?"
LABEL2KEY = {"bona-fide": 0, "spoof": 1}
LABEL2ANS = {0: "Real.", 1: "Fake."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="add_llm/data/itw/release_in_the_wild")
    parser.add_argument("--out_jsonl", default="add_llm/data/itw_audio.jsonl")
    parser.add_argument("--out_meta", default="add_llm/data/itw_meta.csv")
    args = parser.parse_args()

    meta_path = os.path.join(args.src, "meta.csv")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta.csv not found in {args.src}")

    rows = []
    with open(meta_path) as f:
        for row in csv.DictReader(f):
            fname = row["file"]
            label = row["label"].strip().lower()
            if label not in LABEL2KEY:
                print(f"skip unknown label: {fname} -> {label}")
                continue
            key = LABEL2KEY[label]
            wav_path = os.path.join(args.src, fname)
            if not os.path.exists(wav_path):
                print(f"WARN missing wav: {wav_path}")
                continue
            rows.append({
                "name": fname,
                "path": wav_path,
                "key": key,
                "system_id": row.get("speaker", "-"),
            })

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
            w.writerow([r["name"], r["path"], r["key"], r["system_id"]])

    n_real = sum(1 for r in rows if r["key"] == 0)
    n_fake = sum(1 for r in rows if r["key"] == 1)
    print(f"total={len(rows)} (real={n_real}, fake={n_fake})")
    print(f"jsonl -> {args.out_jsonl}")
    print(f"meta  -> {args.out_meta}")


if __name__ == "__main__":
    main()
