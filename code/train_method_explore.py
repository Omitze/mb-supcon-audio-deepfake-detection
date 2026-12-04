"""Method exploration trainer: three candidate methods for LLM-based ADD.

Direction 4  (--method enc_supcon): SupCon on the AUDIO-ENCODER representation
    (mean-pooling of audio-token hidden states) instead of the LLM last token.
Direction 1  (--method multi_layer): multi-layer LLM hidden-state fusion +
    a binary classification head (CE loss) on top of the fused representation.
Direction 1+4 (--method multi_enc): multi-layer fusion + classification head
    AND audio-level SupCon (both losses jointly).

All methods keep the ALLM4ADD-style SFT (LoRA + trainable audio tower) as the
base; they only differ in the auxiliary branch and/or the scoring head.

Base code mirrors train_ac_sft.py (3 bug fixes included: collate mask via
assistant token, SupCon position via last non-pad / audio region, 2r2f batch).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import soundfile as sf
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoProcessor,
    Qwen2AudioForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

AUDIO_TOKEN = "<|audio_bos|><|AUDIO|><|audio_eos|>"
AUDIO_BOS_ID = 151647
AUDIO_EOS_ID = 151648
ASSISTANT_TOKEN_ID = 77091


def build_prompt(question: str) -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{AUDIO_TOKEN}{question}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


class AddDataset(Dataset):
    def __init__(self, jsonl_path: str, meta_path: str):
        meta = {}
        import csv
        with open(meta_path) as f:
            for row in csv.DictReader(f):
                meta[row["path"]] = int(row["key"])
        self.items = []
        with open(jsonl_path) as f:
            for line in f:
                rec = json.loads(line)
                msgs = rec["messages"]
                path = msgs[0]["audio"]
                self.items.append(
                    {
                        "audio": path,
                        "question": msgs[0]["content"],
                        "answer": msgs[1]["content"],
                        "label": meta[path],
                    }
                )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        wav, _ = sf.read(it["audio"], dtype="float32")
        return {
            "audio": wav,
            "prompt": build_prompt(it["question"]),
            "answer": it["answer"],
            "label": it["label"],
        }


class StratifiedBatchSampler:
    def __init__(self, dataset, batch_size, n_real_per_batch, shuffle=True, seed=0):
        real_idx = [i for i in range(len(dataset)) if dataset.items[i]["label"] == 0]
        fake_idx = [i for i in range(len(dataset)) if dataset.items[i]["label"] == 1]
        self.real_idx, self.fake_idx = real_idx, fake_idx
        self.batch_size = batch_size
        self.n_real = n_real_per_batch
        self.shuffle = shuffle
        self.rng = random.Random(seed)

    def __iter__(self):
        real = list(self.real_idx)
        fake = list(self.fake_idx)
        if self.shuffle:
            self.rng.shuffle(real)
            self.rng.shuffle(fake)
        batches = []
        fr = 0
        n_batches = len(real) // self.n_real
        for b in range(n_batches):
            batch = real[b * self.n_real:(b + 1) * self.n_real]
            need = self.batch_size - len(batch)
            batch += fake[fr:fr + need]
            fr += need
            if self.shuffle:
                self.rng.shuffle(batch)
            batches.append(batch)
        return iter(batches)

    def __len__(self):
        return len(self.real_idx) // self.n_real


def collate_fn(batch, processor):
    audios = [b["audio"] for b in batch]
    texts = []
    labels = []
    for b in batch:
        texts.append(b["prompt"] + b["answer"])
        labels.append(b["label"])
    inputs = processor(audio=audios, text=texts, padding=True, return_tensors="pt",
                       sampling_rate=16000)
    label_ids = inputs["input_ids"].clone()
    label_ids[inputs["input_ids"] == processor.tokenizer.pad_token_id] = -100
    for i in range(label_ids.size(0)):
        asst = (inputs["input_ids"][i] == ASSISTANT_TOKEN_ID).nonzero()
        if asst.numel() > 0:
            start = asst[0].item() + 1
            label_ids[i, : start] = -100
        else:
            label_ids[i, :] = -100
    inputs["labels"] = label_ids
    inputs["supcon_labels"] = torch.tensor(labels, dtype=torch.long)
    return inputs


def extract_audio_region(hs, input_ids, pad_token_id):
    """Mean-pool hidden states over the audio region [audio_bos+1 : audio_eos).

    hs: (B, S, H), input_ids: (B, S). Returns (B, H).
    """
    B, S, H = hs.shape
    dev = hs.device
    bos = (input_ids == AUDIO_BOS_ID).float().argmax(dim=1)   # first bos pos
    eos = (input_ids == AUDIO_EOS_ID).float().argmax(dim=1)   # first eos pos
    positions = torch.arange(S, device=dev).unsqueeze(0)      # (1, S)
    mask = (positions > bos.unsqueeze(1)) & (positions < eos.unsqueeze(1))
    mask = mask.float()                                       # (B, S)
    denom = mask.sum(dim=1).clamp(min=1).unsqueeze(-1)        # (B, 1)
    pooled = (hs * mask.unsqueeze(-1)).sum(dim=1) / denom     # (B, H)
    return pooled


def last_nonpad_pos(input_ids, pad_token_id):
    mask = (input_ids != pad_token_id).long()
    return mask.shape[1] - 1 - mask.flip(dims=[1]).argmax(dim=1)


def supcon_loss(features, labels, temperature=0.1):
    B = features.size(0)
    sim = features @ features.T / temperature
    mask = (labels[:, None] == labels[None, :]).float()
    mask.fill_diagonal_(0)
    pos_count = mask.sum(dim=1)
    valid = pos_count > 0
    if not valid.any():
        return features.sum() * 0.0
    pos_sum = (sim * mask).sum(dim=1)
    diag = torch.eye(B, dtype=torch.bool, device=sim.device)
    exp_sim = torch.exp(sim).masked_fill(diag, 0)
    log_denom = torch.log(exp_sim.sum(dim=1) + 1e-8)
    return -(pos_sum[valid] / pos_count[valid] - log_denom[valid]).mean()


def supcon_loss_queue(features, labels, queue_feats, queue_labels, temperature=0.1):
    """SupCon with queue negatives (MoCo-style memory bank).

    Positives come from the current batch (same class); negatives come from
    both the current batch (different class) and a large queue of historical
    projected features.  A large, stable negative pool stabilizes the contrast
    gradient (the root cause of the 2r2f variance) without enlarging the batch.

    features: (B, D) L2-normalized.  queue_feats: (Q, D) normalized, detached.
    queue_labels: (Q,) with -1 for not-yet-filled slots (ignored as negatives).
    """
    B = features.size(0)
    sim_in = features @ features.T / temperature          # (B, B)
    mask = (labels[:, None] == labels[None, :]).float()
    mask.fill_diagonal_(0)
    pos_count = mask.sum(dim=1)
    valid = pos_count > 0
    if not valid.any():
        return features.sum() * 0.0
    pos_sum = (sim_in * mask).sum(dim=1)                  # (B,)

    diag = torch.eye(B, dtype=torch.bool, device=sim_in.device)
    exp_in = torch.exp(sim_in).masked_fill(diag, 0)       # (B, B) in-batch negatives

    if queue_feats is not None and queue_feats.size(0) > 0:
        sim_q = features @ queue_feats.T / temperature    # (B, Q)
        valid_q = (queue_labels >= 0).float().unsqueeze(0)  # (1, Q) filled slots
        neg_q = (labels[:, None] != queue_labels[None, :]).float() * valid_q  # (B, Q)
        exp_q = torch.exp(sim_q) * neg_q                  # (B, Q) queue negatives
        log_denom = torch.log(exp_in.sum(dim=1) + exp_q.sum(dim=1) + 1e-8)
    else:
        log_denom = torch.log(exp_in.sum(dim=1) + 1e-8)
    return -(pos_sum[valid] / pos_count[valid] - log_denom[valid]).mean()


class SupConMemoryBank:
    """FIFO queue of projected features + labels for stable SupCon negatives."""

    def __init__(self, capacity, feat_dim, device):
        self.capacity = capacity
        self.feats = torch.zeros(capacity, feat_dim, device=device)
        self.labels = torch.full((capacity,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    def enqueue(self, feats, labels):
        """feats: (B, D) normalized; labels: (B,) long."""
        B = feats.size(0)
        feats = feats.detach().clone()
        labels = labels.detach().clone()
        if B >= self.capacity:
            self.feats = feats[:self.capacity].clone()
            self.labels = labels[:self.capacity].clone()
            self.filled = self.capacity
            self.ptr = 0
            return
        idx = (self.ptr + torch.arange(B, device=feats.device)) % self.capacity
        self.feats[idx] = feats
        self.labels[idx] = labels
        self.ptr = (self.ptr + B) % self.capacity
        self.filled = min(self.capacity, self.filled + B)

    def state(self):
        """Return filled queue features/labels (or None if empty).

        Returns clones so that the caller's computation graph is isolated from
        later in-place enqueue writes to the shared storage.
        """
        if self.filled == 0:
            return None, None
        return self.feats[:self.filled].clone(), self.labels[:self.filled].clone()


class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim, bias=False),
            nn.ReLU(),
            nn.Linear(in_dim, out_dim, bias=False),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class MultiLayerFusionHead(nn.Module):
    """Direction 1: fuse audio-region pooled hidden states from several layers.

    Each selected layer's audio pooling -> Linear(H -> D) -> concat -> MLP -> 2 logits.
    """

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

    def forward(self, hidden_states_list, input_ids, pad_token_id):
        reps = []
        for i, idx in enumerate(self.layer_indices):
            hs = hidden_states_list[idx]          # (B, S, H)
            pooled = extract_audio_region(hs, input_ids, pad_token_id)
            reps.append(F.relu(self.per_layer[i](pooled)))
        fused = torch.cat(reps, dim=-1)           # (B, D*K)
        return self.head(fused)                   # (B, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["enc_supcon", "multi_layer", "multi_enc"],
                        default="enc_supcon",
                        help="enc_supcon: audio-level SupCon (dir4); "
                             "multi_layer: fusion+CE head (dir1); "
                             "multi_enc: fusion+CE head AND audio SupCon (dir1+4)")
    parser.add_argument("--model_path", default="Qwen2-Audio-7B-Instruct")
    parser.add_argument("--data_path", default="add_llm/data/train_audio.jsonl")
    parser.add_argument("--meta_path", default="add_llm/data/train_meta.csv")
    parser.add_argument("--output_dir", default="add_llm/output/explore")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--n_real_per_batch", type=int, default=2,
                        help="2r2f: each batch has 2 real + 2 fake (SupCon needs >=2 positives)")
    parser.add_argument("--supcon_weight", type=float, default=0.1)
    parser.add_argument("--cls_weight", type=float, default=1.0,
                        help="weight of the fusion-head CE loss (multi_layer / multi_enc)")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--layer_indices", type=str, default="0,8,16,24",
                        help="comma list of layer indices for fusion (relative to hidden_states list)")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_seed", type=int, default=None,
                        help="independent sampler seed; defaults to --seed for backward compatibility")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=-1, help="debug: stop early")
    # ---- stabilization options (default-off: reproduce original behavior) ----
    parser.add_argument("--grad_accum", type=int, default=1,
                        help="gradient accumulation steps (larger effective batch)")
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--audio_tower_lr", type=float, default=0.0,
                        help="separate lr for audio-tower params; 0 = same as --lr")
    parser.add_argument("--ema_decay", type=float, default=0.0,
                        help="EMA of trainable weights; 0 = off (e.g. 0.999)")
    parser.add_argument("--supcon_warmup_frac", type=float, default=0.0,
                        help="linearly ramp supcon weight from 0 over this fraction of an epoch")
    parser.add_argument("--supcon_queue_size", type=int, default=0,
                        help="MoCo-style memory-bank queue size for SupCon negatives; "
                             "0 = off (in-batch SupCon only)")
    args = parser.parse_args()

    init_seed = args.seed
    data_seed = args.seed if args.data_seed is None else args.data_seed
    torch.manual_seed(init_seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2AudioForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    for name, param in model.named_parameters():
        if "audio_tower" in name:
            param.requires_grad = True
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    hidden_size = model.config.text_config.hidden_size
    pad_id = processor.tokenizer.pad_token_id

    # ---- auxiliary modules by method ----
    proj_head = None
    cls_head = None
    queue = None
    if args.method in ("enc_supcon", "multi_enc"):
        proj_head = ProjectionHead(hidden_size).to("cuda:0")
        if args.supcon_queue_size > 0:
            queue = SupConMemoryBank(args.supcon_queue_size, 128, "cuda:0")
            print(f"SupCon memory bank: queue_size={args.supcon_queue_size}")
    if args.method in ("multi_layer", "multi_enc"):
        layer_idx = [int(x) for x in args.layer_indices.split(",")]
        cls_head = MultiLayerFusionHead(hidden_size, layer_idx).to("cuda:0")
    print(f"[{args.method}] proj_head={proj_head is not None}, cls_head={cls_head is not None}")

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if proj_head:
        named_trainable += [(f"proj_head.{n}", p) for n, p in proj_head.named_parameters()]
    if cls_head:
        named_trainable += [(f"cls_head.{n}", p) for n, p in cls_head.named_parameters()]
    trainable = [p for _, p in named_trainable]
    if args.audio_tower_lr > 0:
        tower_ids = {id(p) for n, p in named_trainable if "audio_tower" in n}
        groups = [
            {"params": [p for p in trainable if id(p) in tower_ids], "lr": args.audio_tower_lr},
            {"params": [p for p in trainable if id(p) not in tower_ids], "lr": args.lr},
        ]
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.1)
    else:
        opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    ema = None
    if args.ema_decay > 0:
        ema = {n: p.detach().float().clone() for n, p in named_trainable}
        print(f"EMA enabled: decay={args.ema_decay} over {len(ema)} tensors")

    dataset = AddDataset(args.data_path, args.meta_path)
    sampler = StratifiedBatchSampler(dataset, args.batch_size, args.n_real_per_batch, seed=data_seed)
    loader = DataLoader(
        dataset, batch_sampler=sampler, num_workers=4,
        collate_fn=lambda b: collate_fn(b, processor),
    )
    total_steps = len(loader) * args.epochs // max(1, args.grad_accum)
    scheduler = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=int(total_steps * 0.01), num_training_steps=total_steps
    )

    os.makedirs(args.output_dir, exist_ok=True)
    run_config = vars(args).copy()
    run_config.update({"init_seed": init_seed, "data_seed": data_seed,
                       "sampler_class": "StratifiedBatchSampler",
                       "command": " ".join([sys.executable] + sys.argv)})
    try:
        run_config["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        run_config["git_head"] = "unavailable"
    with open(os.path.join(args.output_dir, "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2)
    print(f"Run seeds: init_seed={init_seed}, data_seed={data_seed}")
    diagnostics_path = os.path.join(args.output_dir, "diagnostics.jsonl")
    diagnostics_file = open(diagnostics_path, "w", buffering=1)
    train_start_time = time.time()
    step = 0
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(loader, desc=f"epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            supcon_labels = batch.pop("supcon_labels").to("cuda:0")
            batch = {k: v.to("cuda:0") if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            out = model(**batch, output_hidden_states=True)
            lm_loss = out.loss
            total_loss = lm_loss

            log_post = {}
            if proj_head is not None:
                hs_last = out.hidden_states[-1]
                # audio-region representation (direction 4)
                audio_rep = extract_audio_region(hs_last, batch["input_ids"], pad_id)
                proj = proj_head(audio_rep.float())
                if queue is not None:
                    q_feats, q_labels = queue.state()
                    con = supcon_loss_queue(proj, supcon_labels, q_feats, q_labels,
                                            temperature=args.temperature)
                    queue.enqueue(proj, supcon_labels)
                else:
                    con = supcon_loss(proj, supcon_labels, temperature=args.temperature)
                sw = args.supcon_weight
                if args.supcon_warmup_frac > 0:
                    warm = min(1.0, step / max(1.0, args.supcon_warmup_frac * len(loader)))
                    sw = sw * warm
                total_loss = total_loss + sw * con
                log_post["con"] = con.item()
                diagnostics = {"step": step, "epoch": epoch, "lm_loss": lm_loss.item(),
                               "supcon_loss": con.item(), "supcon_weight": sw}
                if step % 50 == 0:
                    with torch.no_grad():
                        centered = proj.float() - proj.float().mean(dim=0, keepdim=True)
                        singular_prob = torch.linalg.svdvals(centered).square().softmax(dim=0)
                        rank_numerator = -(singular_prob * singular_prob.log()).sum()
                        diagnostics["embedding_effective_rank"] = (
                            rank_numerator.exp().item() if rank_numerator >= 0
                            else -1.0 / rank_numerator.item()
                        )
                        diagnostics["embedding_cosine_std"] = (
                            (proj @ proj.T)[~torch.eye(proj.size(0), dtype=torch.bool, device=proj.device)]
                            .std().item()
                        )
                diagnostics_file.write(json.dumps(diagnostics) + "\n")

            if cls_head is not None:
                logits2 = cls_head(out.hidden_states, batch["input_ids"], pad_id)
                cls_loss = F.cross_entropy(logits2, supcon_labels)
                total_loss = total_loss + args.cls_weight * cls_loss
                log_post["cls"] = cls_loss.item()

            (total_loss / max(1, args.grad_accum)).backward()
            if (step + 1) % max(1, args.grad_accum) == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad()
                if ema is not None:
                    with torch.no_grad():
                        for n, p in named_trainable:
                            ema[n].mul_(args.ema_decay).add_(p.detach().float(), alpha=1 - args.ema_decay)
            pbar.set_postfix(lm=f"{lm_loss.item():.3f}", **log_post)
            step += 1
            if args.max_steps > 0 and step >= args.max_steps:
                break
        if args.max_steps > 0 and step >= args.max_steps:
            break

    if ema is not None:
        with torch.no_grad():
            for n, p in named_trainable:
                p.copy_(ema[n].to(p.dtype))
        print("EMA weights loaded into model before saving")
    model.save_pretrained(args.output_dir)
    audio_state = {
        k.replace("base_model.model.", ""): v.detach().cpu().clone()
        for k, v in model.named_parameters()
        if "audio_tower" in k and v.requires_grad
    }
    if audio_state:
        torch.save(audio_state, os.path.join(args.output_dir, "audio_tower_trainables.bin"))
    if proj_head is not None:
        torch.save(proj_head.state_dict(), os.path.join(args.output_dir, "proj_head.pt"))
    if cls_head is not None:
        torch.save(cls_head.state_dict(), os.path.join(args.output_dir, "cls_head.pt"))
    # meta for inference
    with open(os.path.join(args.output_dir, "explore_meta.json"), "w") as f:
        json.dump({
            "method": args.method,
            "hidden_size": hidden_size,
            "layer_indices": [int(x) for x in args.layer_indices.split(",")],
            "has_cls_head": cls_head is not None,
            "has_proj_head": proj_head is not None,
        }, f)
    diagnostics_file.close()
    with open(os.path.join(args.output_dir, "train_complete.json"), "w") as f:
        json.dump({"init_seed": init_seed, "data_seed": data_seed, "steps": step,
                   "epochs": args.epochs, "wall_time_seconds": time.time() - train_start_time,
                   "config": run_config}, f, indent=2)
    print(f"Saved {args.method} model to {args.output_dir}")


if __name__ == "__main__":
    main()
