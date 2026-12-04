# MB-SupCon: Reliable Contrastive Tuning for Audio Deepfake Detection

Official implementation of **Stable In-Domain, Broken Unseen: Seed Instability in Contrastive Tuning of Audio LLMs for Deepfake Detection**.

MB-SupCon studies the effect of initialization and data order on Qwen2-Audio detectors. It mean-pools top-layer hidden states over the audio region, maps them to 128-dimensional embeddings, and adds a class-balanced FIFO memory bank of gradient-detached cross-step negatives to supervised contrastive learning. The language-model loss remains active. The projection head and bank are discarded at inference, which uses the Fake/Real logits.

## Repository contents

- Complete data preprocessing, training, inference, evaluation, and diagnostic plotting code.
- Commands for a single run, five seeds, and fixed-initialization data-order controls.
- Qwen2-Audio loss and embedding-diagnostic figures for three newly logged runs.
- No audio, datasets, model weights, checkpoints, raw scores, or experiment-result tables.

## Requirements

- Linux, Python 3.10, Conda, and a CUDA-capable GPU.
- The reported experiments used PyTorch 2.6.0 with CUDA 12.4 and NVIDIA A800 80GB GPUs.
- Training requires approximately 34GB of GPU memory in the reported configuration. Inference requires approximately 24GB. Other GPUs may work but have not been validated here.
- Sufficient storage for Qwen2-Audio-7B-Instruct and the audio datasets.

## 1. Install

```bash
git clone <YOUR_REPOSITORY_URL>.git
cd <YOUR_REPOSITORY_DIRECTORY>
conda create -n mb-supcon python=3.10 -y
conda activate mb-supcon
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

`requirements.txt` pins the core versions used in the experiments and selects the CUDA 12.4 PyTorch wheel index. Choose the wheel that matches your NVIDIA driver. SoundFile requires the system `libsndfile` library, available on Ubuntu with `sudo apt-get install libsndfile1`.

## 2. Download the pretrained model

Download [Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct) from Hugging Face. Model downloads and use are subject to its license and access terms.

```bash
export MODEL_PATH=/path/to/Qwen2-Audio-7B-Instruct
```

You can also set `MODEL_PATH=Qwen/Qwen2-Audio-7B-Instruct` to load it through Hugging Face.

## 3. Obtain and preprocess the datasets

Download the datasets from their official sources and follow their licenses and access conditions. The repository does not redistribute them.

| Dataset | Required source layout | Preprocessing command |
|---|---|---|
| ASVspoof 2019 LA | `data/asvspoof/{train,validation,test}-00000-of-00001.parquet` with audio bytes and labels | See below |
| In-the-Wild | `data/itw/release_in_the_wild/{meta.csv,*.wav}` | `python code/prep_itw.py --src data/itw/release_in_the_wild` |
| CodecFake | `data/codecfake/data/partition*.parquet` | `python code/prep_codecfake.py --src data/codecfake` |

ASVspoof preprocessing expects the Parquet conversion of the official LA corpus with `train`, `validation`, and `test` splits. If you use a Hugging Face mirror, download its Parquet files into `data/asvspoof/` and verify the expected schema before preprocessing.

```bash
python code/prep_data.py --data_dir data/asvspoof --split train
python code/prep_data.py --data_dir data/asvspoof --split validation
python code/prep_data.py --data_dir data/asvspoof --split test
```

The ITW release contains `meta.csv` and 31,779 WAV clips. Obtain it through the authors' official distribution channel linked from the [Interspeech paper](https://www.isca-archive.org/interspeech_2022/muller22_interspeech.html), then run:

```bash
python code/prep_itw.py \
  --src data/itw/release_in_the_wild \
  --out_jsonl data/itw_audio.jsonl \
  --out_meta data/itw_meta.csv
```

The CodecFake release is available through [Zenodo](https://doi.org/10.5281/zenodo.11171708). Its Parquet distribution provides `data/partition*.parquet`. The dataset carries its own license, including the CC BY-NC-ND 4.0 terms stated by its distributor. To reproduce the 2,000-utterance subset:

```bash
python code/prep_codecfake.py \
  --src data/codecfake \
  --max_samples 2000 --seed 42 \
  --wav_dir data/codecfake_wav \
  --out_jsonl data/codecfake_audio.jsonl \
  --out_meta data/codecfake_meta.csv
```

This samples 1,000 real and 1,000 fake utterances without generator stratification and resamples audio to 16kHz. Expected evaluation sizes are 71,237 for LA, 31,779 for ITW, and 2,000 for CodecFake.

## 4. Run one matched experiment

The script trains a model and evaluates it on LA, ITW, and CodecFake.

```bash
# no-MB, seed 101, GPU 0
bash scripts/run_single.sh nomb 101 101 0

# MB-SupCon with K=512
bash scripts/run_single.sh mb 101 101 0
```

Usage:

```text
bash scripts/run_single.sh nomb|mb [init_seed] [data_seed] [gpu]
```

Both methods use six epochs, batch size 8 with four real and four fake utterances, LoRA rank 64, SupCon weight 0.01, temperature 0.1, EMA decay 0.999, and a contrastive warmup over the first 10% of the first epoch. Set `MODEL_PATH` before running.

Results are written to `outputs/{nomb|mb}_init{seed}_data{seed}/`, including `summary_la.json`, `summary_itw.json`, and `summary_cf.json`. The run also records its full configuration, initialization seed, sampler seed, command, and per-step loss diagnostics.

## 5. Reproduce the five-seed and data-order matrices

The following command sequentially runs no-MB and MB-SupCon over seeds 101, 202, 303, 404, and 505. It then fixes initialization at 202 and adds data seeds 101 and 303 for each method. It covers 14 unique training units and 42 evaluations when completed.

```bash
bash scripts/run_seed_matrix.sh 0
python scripts/summarize_results.py
```

Use separate output directories or a scheduler for parallel execution. Do not write concurrent jobs to the same output directory. The full matrix is computationally expensive; start with `run_single.sh` to validate your environment.

## 6. Generate diagnostic figures

```bash
python code/plot_qwen_diagnostics.py \
  --nomb outputs/nomb_init101_data101/diagnostics.jsonl \
  --mb outputs/mb_init101_data101/diagnostics.jsonl \
  --data-seed 101 \
  --output figures/qwen_diagnostics_data101
```

The plotting command produces PNG and PDF outputs. Effective rank uses normalized squared singular values of centered batch embeddings. The cosine-spread panel shows the standard deviation of off-diagonal pairwise cosine similarities.

The included figures correspond to three newly logged Qwen2-Audio runs: seed 505, and fixed initialization 202 with data order 101 or 303. The original three Qwen2-Audio seeds did not retain per-step traces. These figures show training dynamics for their respective runs and are not recovered traces from the original experiments.

![Qwen2-Audio seed 505 diagnostics](figures/qwen_diagnostics_seed505.png)

<details>
<summary>Additional fixed-initialization diagnostic figures</summary>

![Qwen2-Audio diagnostics for data order 101](figures/qwen_diagnostics_data101.png)

![Qwen2-Audio diagnostics for data order 303](figures/qwen_diagnostics_data303.png)

</details>

## Project structure

```text
code/
  prep_data.py                 ASVspoof LA preprocessing
  prep_itw.py                  In-the-Wild preprocessing
  prep_codecfake.py            CodecFake sampling and resampling
  train_method_explore.py      MB-SupCon trainer and diagnostics
  infer_method_explore.py      Fake/Real logit inference
  analyze_results.py           EER, AUC, and accuracy evaluation
  capture_xlsr_supcon_loss.py  Frozen-XLS-R diagnostic capture
  plot_qwen_diagnostics.py     Training diagnostic figures
scripts/
  run_single.sh                Train and evaluate one configuration
  run_seed_matrix.sh           Complete seed and data-order matrix
  summarize_results.py         Per-run and five-seed summaries
figures/                       Qwen2-Audio diagnostic figures
requirements.txt               Pinned core dependencies
```

## Scope and reproducibility

- The audio-question template is `Is this audio real or fake?`, with answers `Fake.` and `Real.`.
- Spoofed audio is the positive class for EER and AUC.
- `--data_seed` defaults to `--seed`, preserving the original coupled-seed behavior. Setting it separately isolates data order with fixed initialization.
- Reproduction requires the exact dataset releases, preprocessing, model weights, and software environment. Hardware and nondeterministic kernels can change numerical results.
- The included figures and source code are provided for inspection and reproduction; they do not replace the paper's evaluation protocol.

## Citation

Citation metadata will be added when the paper is publicly available.
