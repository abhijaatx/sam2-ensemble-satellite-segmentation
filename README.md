# SAM 2 Ensemble and Error Analysis for Satellite Image Segmentation

This repository contains training and evaluation code for adapting SAM 2 Tiny and SAM 2 Base+ to nine-class land-use and land-cover segmentation on OpenEarthMap.

The project studies whether the two SAM 2 variants make complementary errors and whether class-aware fusion can improve the final segmentation.

## Project scope

- Independently fine-tune SAM 2 Tiny and SAM 2 Base+.
- Adapt the image encoders with LoRA.
- Use multi-scale convolutional preprocessing and channel attention.
- Decode features with a SegFormer-style segmentation head.
- Compare class-wise errors, ablations, reproduced baselines, and four-view test-time augmentation.
- Fuse model outputs using class-aware rules.

The final reported fusion configuration achieved 80.98% mean Dice, 80.96% mean recall, and 0.7711 Cohen's kappa on 384 matched OpenEarthMap validation pairs.

## Repository contents

- `sam2_tiny_hybrid_train.py`: Training pipeline for the SAM 2 Tiny branch.
- `sam2_baseplus_hybrid_train.py`: Training pipeline for the SAM 2 Base+ branch.
- `sam2_tiny_baseplus_ensemble_eval.py`: Matched-pair evaluation, class-wise analysis, test-time augmentation, and ensemble evaluation.
- `requirements.txt`: Python dependencies.

Datasets, SAM 2 checkpoints, LoRA adapters, and generated evaluation images are not included.

## Requirements

The training scripts expect the `facebookresearch/sam2` package and its model configuration files. They also use PyTorch, PEFT, Albumentations, OpenCV, NumPy, tqdm, and Matplotlib.

Install SAM 2 according to its official repository instructions, then install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install torch torchvision
python3 -m pip install -r requirements.txt
```

## Data layout

The scripts expect paired GeoTIFF images and masks. Update the dataset paths in the scripts for your local environment.

```text
openearthmap/
├── images/
│   ├── train/
│   └── val/
└── label/
    ├── train/
    └── val/
```

The training code uses 1024 × 1024 resized inputs and nine segmentation classes.

## Training

Before running either training script, update:

- `IMAGE_DIR` and `MASK_DIR`.
- `SAM2_CHECKPOINT`.
- The SAM 2 configuration path.
- The output directory for saved adapters and segmentation-head weights.

Run the two branches separately:

```bash
python3 sam2_tiny_hybrid_train.py
python3 sam2_baseplus_hybrid_train.py
```

The scripts save the LoRA-adapted encoder and the trainable hybrid preprocessing and segmentation-head weights. Checkpoint files should be stored outside Git.

## Ensemble evaluation

Update the validation image and mask paths and the saved adapter/checkpoint paths in `sam2_tiny_baseplus_ensemble_eval.py`, then run:

```bash
python3 sam2_tiny_baseplus_ensemble_eval.py
```

The evaluation script produces aggregate metrics, per-class IoU analysis, qualitative comparisons, and ensemble visualizations.

## Results

On 384 matched OpenEarthMap validation pairs, the final fusion setup reported:

| Metric | Result |
| --- | ---: |
| Mean Dice | 80.98% |
| Mean recall | 80.96% |
| Cohen's kappa | 0.7711 |

## Citation and attribution

This project builds on SAM 2, LoRA, SegFormer-style feature decoding, and the OpenEarthMap dataset. Please follow the licenses and citation requirements of each upstream project and dataset before redistribution or commercial use.
