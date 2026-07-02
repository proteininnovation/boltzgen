# BoltzGen on NVIDIA Blackwell (sm_120) — IPI note

**BoltzGen runs on Blackwell / RTX PRO 6000 (`sm_120`) with NO source changes** — the cleanest of the
IPI Blackwell tool set. Used on gnode2. **Validated end-to-end 2026-07-02**: the full 6-step pipeline
(design → inverse_folding → folding → design_folding → analysis → filtering) produced ranked binder
designs for target 1g13.

## Why it just works

`pip install boltzgen` (v0.3.2) pulls **torch 2.12.1+cu130** (CUDA 13.0), which supports `sm_120`
natively — so unlike the JAX/AF2 tools, no cu128 override and no source patches are needed. It also
bundles `cuequivariance` fast kernels.

## Install (as used on gnode2)

```bash
conda create -n boltzgen python=3.12 && conda activate boltzgen
pip install boltzgen
export HF_HOME=/path/to/weights          # ~6 GB of PUBLIC HuggingFace weights land here
boltzgen download all                    # no token needed
# run (GPU):
boltzgen run <design_spec>.yaml --output out/ --protocol protein-anything --num_designs 10 --budget 2
```

Verified: `torch 2.12.1+cu130` matmul on the RTX PRO 6000 (`sm_120`) OK; example design run completed
all six steps and wrote `final_ranked_designs/`.

This branch is a courtesy mirror — no code changes vs upstream `HannesStark/boltzgen`.
