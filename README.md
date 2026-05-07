# Visual Prompting vs. Optimized Specialists

Reference implementation accompanying the Master's thesis *Visual Prompting vs. Optimized Specialists: Evaluating Retrieval-Augmented Foundation Models for Zero-Shot Cell Segmentation* (Henri Bürgener, Leipzig University, 2026).

The pipeline retrieves a semantically similar reference image from a pre-indexed FAISS database using DINOv3 embeddings and injects the reference object's feature representation into Segment Anything Model 3 (SAM 3) via the Exemplar Encoder, replacing the text prompt with a dense visual conditioning signal. Specialist baselines (Cellpose `cyto3`, StarDist `2D_versatile_he`/`2D_versatile_fluo`) are tuned per image with Bayesian Optimization to establish an upper-bound reference.

## Repository layout

```
.
├── README.md
├── requirements.txt
├── pipeline/                       Inference scripts (Visual RAG, text, tiling, post-hoc filter)
│   ├── image_utils.py
│   ├── rag_utils.py                DINOv3 embedding engine
│   ├── rag_retriever.py            FAISS top-k retriever
│   ├── rag_build_database.py       Build a new FAISS database over an image folder
│   ├── run_sam3_batch.py           Visual RAG inference (k=2 default)
│   ├── run_sam3_text.py            Text-prompting baseline
│   ├── run_sam3_tiling.py          2x2 tiling refinement
│   └── post_hoc_filter.py          Confidence filter (τ=0.45)
├── data/                           Pre-built FAISS database over CellBinDB
│   ├── cellbindb_whole_img_dinov3.index
│   ├── cellbindb_whole_img_metadata.pkl
│   └── cellbindb_siblings.json
└── evaluation/                     Thesis evaluation scripts (mAP/PQ, Wilcoxon, baselines)
    ├── compute_pixel_dice.py
    ├── postprocess_tiling_masks.py
    ├── update_tiling_wilcoxon.py
    ├── run_cellpose_benchmark.py
    └── run_stardist_benchmark.py
```

## Setup

```bash
python3.10 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# SAM 3 is not on PyPI yet; install it separately
pip install git+https://github.com/facebookresearch/sam3
```

The DINOv3 ViT-B/16 and SAM 3 checkpoints used in the thesis are gated on Hugging Face. Authenticate once:

```bash
huggingface-cli login
```

## Models (auto-downloaded on first use)

| Component | Source | Approx. size |
|---|---|---|
| DINOv3 ViT-B/16 | `facebook/dinov3-vitb16-pretrain-lvd1689m` (HF, gated) | 342 MB |
| SAM 3 | `facebook/sam3` (HF, gated) | ~1 GB |
| Cellpose `cyto3` | downloaded by `cellpose` on first run | 26 MB |
| StarDist `2D_versatile_he` / `2D_versatile_fluo` | downloaded by `stardist` on first run | 2 × 18 MB |

No checkpoints are committed to this repository.

## Dataset

The pre-built FAISS index in `data/` was produced from the [CellBinDB](https://doi.org/10.1093/gigascience/giaf069) benchmark (1043 images across six modalities). The metadata stores image paths *relative to a directory called `CellBinDB/`*, so to *use* the prebuilt index for retrieval, the CellBinDB images must be available at that location.

To build a custom database over your own image collection (any folder of `*-img.tif` paired with `*-instancemask.tif`), see *Building a custom RAG database* below.

## Quickstart — segment a folder of images

```bash
# 1. Visual RAG (the thesis's main contribution)
python -m pipeline.run_sam3_batch \
    --dataset-root /path/to/CellBinDB \
    --output-dir SAM3_RAG_Results \
    --db-folder data \
    --rag-rank 2 \
    --score-threshold 0.35

# 2. Tiling refinement (run after step 1)
python -m pipeline.run_sam3_tiling \
    --dataset-root /path/to/CellBinDB \
    --output-dir SAM3_Tiling_Batch_Results \
    --db-folder data \
    --tile-score-threshold 0.25

# 3. Post-hoc confidence filter (the thesis's τ=0.45 operating point)
python -m pipeline.post_hoc_filter \
    --input-dir SAM3_Tiling_Batch_Results \
    --gt-dir /path/to/CellBinDB \
    --thresholds 0.45

# Optional: text-prompt baseline
python -m pipeline.run_sam3_text \
    --dataset-root /path/to/CellBinDB \
    --output-dir SAM3_Text_Results \
    --text-prompt "cell"
```

Each script accepts `--help` for the full list of options.

## Building a custom RAG database

```bash
python -m pipeline.rag_build_database \
    --dataset-root /path/to/your/images \
    --output-dir custom_db/
```

Then point any inference script at the new index via `--db-folder custom_db`.

## Reproducing the thesis evaluation

After running the inference scripts above on CellBinDB, the evaluation scripts in `evaluation/` reproduce the figures and tables in the thesis. They expect all result folders to live under a single root, set via the `MASTERARBEIT_DATA_DIR` environment variable:

```bash
export MASTERARBEIT_DATA_DIR=/path/to/your/results_root

# Specialist baselines (per-image Bayesian optimisation)
python evaluation/run_cellpose_benchmark.py
python evaluation/run_stardist_benchmark.py

# Pixel-level Dice across all methods
python evaluation/compute_pixel_dice.py

# Tiling post-processing + per-threshold metrics
python evaluation/postprocess_tiling_masks.py

# Pairwise Wilcoxon signed-rank tests on mAP and PQ
python evaluation/update_tiling_wilcoxon.py
```

`MASTERARBEIT_DATA_DIR` is expected to contain `CellBinDB/` plus the `SAM3_*_Results/`, `Cellpose_Optimization_Results/`, and `StarDist_Optimization_Results/` directories produced above.

## Hardware

All thesis experiments ran on a single NVIDIA GeForce RTX 4060 (8 GB VRAM) with BFloat16 mixed precision via PyTorch AMP. CPU-only execution is possible but slow.

## License

Code in this repository is released under the MIT License. The third-party models and datasets ship under their own terms:

- **SAM 3** — Meta SAM 3 license (see Hugging Face model card).
- **DINOv3** — Meta DINOv3 license (see Hugging Face model card; gated, requires accepting Meta's terms).
- **Cellpose** — BSD-3-Clause.
- **StarDist** — BSD-3-Clause.
- **CellBinDB dataset** — see the dataset's original license.
