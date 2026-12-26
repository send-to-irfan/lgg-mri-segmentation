# Brain MRI Lesion Segmentation (LGG, U-Net)

[![Open in Colab]( https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/send-to-irfan/maia-lgg-mri-segmentation/blob/main/notebooks/train_colab.ipynb)

**Modality:** MRI (segmentation)
**Dataset:** [mateuszbuda/lgg-mri-segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
**Task:** segmentation

FLAIR abnormality segmentation on 110 patients, split by patient to avoid leakage.

## What this project tries to beat
Public notebooks usually split by slice (leaky) and report inflated Dice. This uses a patient-level split and reports Dice/IoU including tumour-only slices.

## Method
- Backbone: `convnext_small.fb_in22k_ft_in1k` (configurable), AdamW + cosine schedule, AMP, EMA weights, flip test-time augmentation.
- Leakage-aware splitting with a fixed 15% held-out test set that is never used for model selection.
- Honest baseline: `--baseline` trains a plain ResNet50 on the **identical split**.
- Explainability: Grad-CAM overlays (classification) / prediction overlays (segmentation).

<!-- METHOD -->
## Methodology and experimental setup
- **Data splitting.** All images are pooled, then a fixed **15% test set** is held out with seed 42 and never used to choose a model. Segmentation uses a **patient-level** split (`GroupShuffleSplit` by patient id), so no patient appears on both sides. Training uses one split of the remaining 85%: about 70% of all images for training and 15% for validation (used for early stopping and model selection). In the published run this gave 533 test images.

- **Methodology.** U-Net (`segmentation-models-pytorch`) with a `efficientnet-b4` encoder, ImageNet-pretrained. Fine-tuned end to end with AdamW, linear warm-up then cosine decay, mixed precision, gradient clipping, EMA weights and flip test-time augmentation. Augmentation: hflip, brightness_contrast, rotation up to 20 degrees.

- **Experimental setup** (seed 42, one run per configuration):

| setting | ours | baseline |
|---|---|---|
| backbone | efficientnet-b4 U-Net | resnet34 U-Net |
| image size | 256 | 256 |
| max epochs (early-stop patience) | 40 (10) | 10 (10) |
| batch size | 16 | 16 |
| learning rate / weight decay | 0.0003 / 0.01 | 0.0003 / 0.01 |
| optimizer | AdamW | AdamW |
| loss | Dice + binary cross-entropy | Dice + BCE |
| folds | 1 | 1 |
| mixup / EMA / TTA | 0 / 0.999 / on | 0 / 0 / off |

- **Evaluation metrics.** Dice and IoU on the test set (mean over test images), plus Dice on tumour-containing slices only, which is the harder number because empty slices are easy to get right.

- **Baseline comparison.** Same split, plain ResNet recipe: dice 0.8621; this recipe: 0.8978, which is **higher** (533 test images). The two recipes also differ in epochs, folds and augmentation, so this is a comparison of recipes, not of backbones alone.

- **Explainability.** Prediction overlays on test images (`results/09_lgg_mri_segmentation/predictions.png`) compare the predicted mask with the ground truth.

- **Limitations.** One seed and one held-out split, so small differences are within noise. No external test set. See the notes under the results table for caveats specific to this run.

- **Future work.** UNet++ vs Unet vs Linknet; Boundary-aware loss; Focal-Tversky loss.
<!-- /METHOD -->

## Results (held-out test split)
<!-- RESULTS -->
| run | model | test metrics |
|---|---|---|
| baseline | Unet-resnet34 | dice=0.8621, iou=0.8320 |
| **ours** | Unet-efficientnet-b4 | dice=0.8978, iou=0.8677 |

![curves.png](results/09_lgg_mri_segmentation/curves.png)
![predictions.png](results/09_lgg_mri_segmentation/predictions.png)
<!-- /RESULTS -->

<!-- NOTES -->
### Notes on these results
Test set: 533 slices. **Not like-for-like:** the baseline is a U-Net with a ResNet34 encoder trained for 10 epochs, ours is a U-Net with an EfficientNet-B4 encoder trained for up to 40 epochs with early stopping (the baseline recipe is 10 epochs), so the Dice gain (0.862 to 0.898) mixes architecture and training length. The split is by patient.
<!-- /NOTES -->

## Reproduce
1. Click the Colab badge, choose a GPU runtime, run all cells (about 20-60 min depending on the project).
2. Unzip the downloaded `results.zip` into `results/`, then `python tools/update_readme.py` and commit.

Check the data layout first (prints images per class):
```bash
python tools/inspect_data.py --config config.yaml --data-root /path/to/data
```

Optional hyper-parameter search (selects on validation only):
```bash
python -m medimg.sweep --config config.yaml --trials 6 --epochs 8
```

Local CPU smoke test (checks the pipeline, no real training):
```bash
pip install -r requirements.txt
python tools/make_fake_data.py data/_fake
python -m medimg.run --config config.yaml --data-root data/_fake/seg --smoke
```
Override anything from the CLI, e.g. `--set train.epochs=30 model.name=tf_efficientnetv2_s.in21k_ft_in1k data.img_size=448`.

## Extension ideas
- UNet++ vs Unet vs Linknet
- Boundary-aware loss
- Focal-Tversky loss
- Test-time augmentation

## Repository layout
`config.yaml` project settings, `medimg/` training library, `configs/` defaults + baseline recipe, `notebooks/` Colab runner, `results/` metrics and figures.

Part of a series of medical-imaging projects: see the [portfolio](https://send-to-irfan.github.io/portfolio/).
