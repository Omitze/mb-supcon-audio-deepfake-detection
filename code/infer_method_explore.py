"""Inference + EER for method-exploration models.

Scoring depends on the method:
- enc_supcon (dir4): score = proj(audio-region rep) distance to class centroids.
    Simpler & more robust: score = cls-logits of a Linear probe... but we did not
    train a probe for enc_supcon. Instead we reuse the ALLM4ADD-style logits
    score (Fake - Real logits at last position) — the SupCon branch only shapes
    the audio representation during training; at test time the LM head scores.
    => identical to infer_eer.py for enc_supcon.
- multi_layer / multi_enc (dir1 / dir1+4): score = cls_head(fused multi-layer
    audio-region reps) -> logit[1] - logit[0] (fake vs real).

This script handles the cls_head methods; for enc_supcon we simply call the
standard logits score path (same as infer_eer.py).
"""
import argparse
import csv
import json
import os

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration

AUDIO_TOKEN = "<|audio_bos|><|AUDIO|><|audio_eos|>"
AUDIO_BOS_ID = 151647
AUDIO_EOS_ID = 151648
FAKE_ID, REAL_ID = 52317, 12768


def convert_audio_state(state, alpha=16.0, r=64):
    scaling = alpha / r
    out = {}
    lora_b_keys = []
    for k, v in state.items():
        if ".lora_B." in k:
            lora_b_keys.append(k)
        elif ".lora_A." not in k:
            out[k.replace(".base_layer", "")] = v
    for k in lora_b_keys:
        prefix = k.rsplit(".lora_B.default.weight", 1)[0]
        w_a = state.get(prefix + ".lora_A.default.weight")
        w_b = state.get(prefix + ".lora_B.default.weight")
        base = state.get(prefix + ".base_layer.weight")
        if w_a is None or base is None:
            continue
        delta = (w_b @ w_a) * scaling
        out[prefix + ".weight"] = base + delta
    return out


def build_prompt(question: str) -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{AUDIO_TOKEN}{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


class EvalDataset(Dataset):
    def __init__(self, jsonl_path: str):
        self.items = []
        with open(jsonl_path) as f:
            for line in f:
                rec = json.loads(line)
                msgs = rec["messages"]
                self.items.append(
                    {"audio": msgs[0]["audio"], "question": msgs[0]["content"]}
                )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        wav, _ = sf.read(it["audio"], dtype="float32")
        return {"audio": wav, "prompt": build_prompt(it["question"]), "name": it["audio"]}


def collate_fn(batch, processor):
    audios = [b["audio"] for b in batch]
    texts = [b["prompt"] for b in batch]
    names = [b["name"] for b in batch]
    inputs = processor(audio=audios, text=texts, padding=True, return_tensors="pt",
                       sampling_rate=16000)
    inputs["names"] = names
    return inputs


def extract_audio_region(hs, input_ids):
    B, S, H = hs.shape
    dev = hs.device
    bos = (input_ids == AUDIO_BOS_ID).float().argmax(dim=1)
    eos = (input_ids == AUDIO_EOS_ID).float().argmax(dim=1)
    positions = torch.arange(S, device=dev).unsqueeze(0)
    mask = (positions > bos.unsqueeze(1)) & (positions < eos.unsqueeze(1))
    mask = mask.float()
    denom = mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
    return (hs * mask.unsqueeze(-1)).sum(dim=1) / denom


class MultiLayerFusionHead(nn.Module):
    def __init__(self, hidden_size, layer_indices, fuse_dim=256):
        super().__init__()
        self.layer_indices = layer_indices
        self.per_layer = nn.ModuleList(
            [nn.Linear(hidden_size, fuse_dim) for _ in layer_indices]
        )
        self.head = nn.Sequential(
            nn.Linear(fuse_dim * len(layer_indices), fuse_dim),
            nn.ReLU(),
            nn.Linear(fuse_dim, 2),
        )

    def forward(self, hidden_states_list, input_ids):
        reps = []
        for i, idx in enumerate(self.layer_indices):
            pooled = extract_audio_region(hidden_states_list[idx], input_ids)
            reps.append(F.relu(self.per_layer[i](pooled)))
        fused = torch.cat(reps, dim=-1)
        return self.head(fused)


def eer_from_scores(scores, labels):
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    thresholds = np.sort(scores)
    fprs, fnrs = [], []
    for th in thresholds:
        pred = (scores >= th).astype(int)
        tp = ((pred == 1) & (labels == 1)).sum()
        fp = ((pred == 1) & (labels == 0)).sum()
        fn = ((pred == 0) & (labels == 1)).sum()
        tn = ((pred == 0) & (labels == 0)).sum()
        fprs.append(fp / max(fp + tn, 1))
        fnrs.append(fn / max(fn + tp, 1))
    fprs, fnrs = np.array(fprs), np.array(fnrs)
    idx = np.argmin(np.abs(fprs - fnrs))
    return (fprs[idx] + fnrs[idx]) / 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="Qwen2-Audio-7B-Instruct")
    parser.add_argument("--adapter_path", default=None)
    parser.add_argument("--audio_tower_ckpt", default=None)
    parser.add_argument("--method", choices=["enc_supcon", "multi_layer", "multi_enc"],
                        required=True)
    parser.add_argument("--data_path", default="add_llm/data/test_audio.jsonl")
    parser.add_argument("--meta_path", default="add_llm/data/test_meta.csv")
    parser.add_argument("--out_path", default="add_llm/output/test_scores.json")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=-1)
    args = parser.parse_args()

    if args.gpu >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    processor = AutoProcessor.from_pretrained(args.model_path)
    processor.tokenizer.padding_side = "left"

    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)
        model = model.merge_and_unload().eval()
        torch.cuda.empty_cache()
        if args.audio_tower_ckpt and os.path.exists(args.audio_tower_ckpt):
            raw = torch.load(args.audio_tower_ckpt, map_location="cpu")
            audio_state = convert_audio_state(raw)
            missing, unexpected = model.load_state_dict(audio_state, strict=False)
            print(f"audio tower ckpt loaded. missing={len(missing)} unexpected={len(unexpected)}")
    else:
        model.eval()

    # load meta
    meta = {}
    with open(args.meta_path) as f:
        for row in csv.DictReader(f):
            meta[row["path"]] = int(row["key"])

    # classification head (dir1 / dir1+4)
    cls_head = None
    if args.method in ("multi_layer", "multi_enc"):
        mj = json.load(open(os.path.join(args.adapter_path, "explore_meta.json")))
        hidden_size = mj["hidden_size"]
        layer_indices = mj["layer_indices"]
        cls_head = MultiLayerFusionHead(hidden_size, layer_indices).to("cuda:0")
        cls_head.load_state_dict(torch.load(
            os.path.join(args.adapter_path, "cls_head.pt"), map_location="cuda:0"))
        cls_head.eval()
        print(f"cls_head loaded: layers={layer_indices}")

    ds = EvalDataset(args.data_path)
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=16,
        collate_fn=lambda b: collate_fn(b, processor),
    )

    scores, labels = {}, {}
    with torch.no_grad():
        for batch in tqdm(loader, desc="infer"):
            names = batch.pop("names")
            batch = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            out = model(**batch, output_hidden_states=(cls_head is not None))
            if cls_head is not None:
                logits2 = cls_head(out.hidden_states, batch["input_ids"])
                diff = (logits2[:, 1] - logits2[:, 0]).float().cpu().tolist()
            else:
                # enc_supcon: standard logits score (Fake - Real)
                logits = out.logits
                final_logits = logits[:, -1, :]
                diff = (final_logits[:, FAKE_ID] - final_logits[:, REAL_ID]).float().cpu().tolist()
            for name, d in zip(names, diff):
                scores[name] = d
                labels[name] = meta[name]

    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    with open(args.out_path, "w") as f:
        json.dump({"scores": scores, "labels": labels}, f, indent=1)
    eer = eer_from_scores(list(scores.values()), list(labels.values()))
    print(f"EER on {len(scores)} test samples: {eer*100:.3f}%")
    print(f"scores saved to {args.out_path}")


if __name__ == "__main__":
    main()
