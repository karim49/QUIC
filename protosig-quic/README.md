# ProtoSig: drift-aware learned signatures for encrypted QUIC service classification

Code for the paper *Drift-aware learned signatures for robust encrypted QUIC service classification*
(Abd El Kader, Morsy, Ghoniemy and Mahmoud, submitted to *Scientific Reports*).

The repository contains everything used for the paper: the drift measurement on the raw data, the
ProtoSig model, the cross-attention transformer baseline, the evaluation on every test flow, and the
scripts that produce the tables and figures.

## Contents

| Path | What it does | Paper |
|---|---|---|
| `drift/raw_stats.py` | Drift between weeks on the raw CSV files: PSI per packet position, per-class server bytes, handshake lookup table | Fig. 1, Supplementary Table S2 |
| `drift/class_stats.py` | Class profiles, mutual information of each input, random-forest probes | Methodology (design) |
| `protosig.py` | Data cache, ProtoSig training and evaluation, ensemble, closed-world (102-class) scoring, latency, paper tables | Tables 1–2, Results |
| `transformer_baseline.py` | Cross-attention transformer retrained in the same pipeline, with and without the drift-aware scheme | Table 1, Supplementary Table S1 |
| `figures/make_figures.py` | Figures 1–3 and Supplementary Fig. S1 | Figures |
| `scripts/01–07_*.sh` | The exact commands behind every reported run | all |

## Requirements

Python 3.11 with a GPU build of TensorFlow 2. Install with

    pip install -r requirements.txt

All runs in the paper used one NVIDIA H200 GPU; training one ProtoSig model takes several hours.

## Data

CESNET-QUIC22 is available from Zenodo (https://doi.org/10.5281/zenodo.7409923) and through the
CESNET DataZoo library. The scripts expect the CSV files of the four weeks in this layout:

    dataset/Quic/            W-2022-44 (training week)
    dataset/Quic_test/W2/    W-2022-45 (development week)
    dataset/Quic_test/W3/    W-2022-46 (held-out test week)
    dataset/Quic_test/W4/    W-2022-47 (held-out test week)

Set `CESNET_QUIC22_ROOT` if the data are elsewhere.

## Reproducing the paper

Run the scripts in order from the repository root (set `PY` to choose the Python interpreter):

    bash scripts/01_drift_analysis.sh            # drift measurement (Fig. 1, Table S2)
    bash scripts/02_prepare_cache.sh             # parse the CSV files once into cache_v2/
    bash scripts/03_final_model.sh               # ProtoSig, seeds 1-3, and the ensemble
    bash scripts/04_ablation.sh                  # Table 2
    bash scripts/05_transformer.sh               # transformer baseline
    bash scripts/06_development_runs.sh          # Supplementary Table S1
    bash scripts/07_closed_world_and_tables.sh   # 102-class scores, latency, tables, figures

Each run writes a folder with `results.json` and `report.md`. The last script collects everything into
`paper_results/` (main results, closed-world results, ablation, latency, per-class results,
confusions and the learned signatures).

### Protocol

The model is trained on W-2022-44 (80/20 split with a fixed seed, 300,000 validation flows for early
stopping). W-2022-45 is the development week. W-2022-46 and W-2022-47 are held out, and every flow of
the three later weeks is scored. The 102-class (closed-world) results remove background flows and give
the three background classes no probability.

### Main settings of ProtoSig

Two views (stable and volatile) with view dropout 0.3; shift augmentation of ±150 bytes on non-full
server packets 3–8; exact client-size tokens and 50-byte server-size tokens; two-branch dilated residual
convolutions (192 and 96 channels); 128-dimensional unit embedding; adaptive number of signatures per
class, K = round(2 log2(1 + n80)); cosine margin loss (S = 16, μ = 0.2); soft class balance (q = 0.5,
4 million flows per epoch); Adam, learning rate 0.002, batch 1,024. All options are listed by
`python protosig.py --help`.

## License

MIT (see `LICENSE`).

## Citation

If you use this code, please cite the paper (reference to be added on publication).
