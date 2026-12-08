# ISICDM2026 Q4 Aortic Dissection Prediction Solution

*Update 11/30/2026*

First of all, I would like to thank ISICDM and competition's host for such an amazing challenge, a lofty goal with high data quality.

I'm also very happy and surprised with sharing my solution in ISICDM 2026. It was such a great journey for me. This solution is trained via 1 x Nvidia RTX5090, but in fact it will not cost more than 20Gb unless setting an unexcepted batch size. 1 x RTX3090 could repreduct result perfectly.

Given one complete non-contrast CT (NCCT) NIfTI volume, this project writes a synthetic CTA on the original voxel grid, a case-level dissection probability and a preview of selected axial slices. The release implements the **B image generator with the frozen Method 1 classifier**, used for the original test-set inference. This is research software.

## Environment

Use Python 3.12. From the repository root, create and activate a virtual environment, then run the setup script. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python setup_environment.py
```

On Linux, activate the environment with `source .venv/bin/activate`. The setup script installs PyTorch, the pinned Python packages, TotalSegmentator 2.18.0 and nnU-Net 2.8.1. It uses TotalSegmentator's downloader to cache the upstream segmentation models for the `total` task, then checks the project checkpoints. A new installation needs access to the package and model download services. The reference system used PyTorch 2.15.0+cu132. Use a wheel compatible with your GPU driver or a CPU build. Set `Config.TORCH_INDEX_URL` during setup if your platform requires a specific PyTorch wheel index.

For an existing installation, the six upstream model directories beginning with Dataset291, Dataset292, Dataset293, Dataset294, Dataset295 and Dataset298 can be reused. Point `TOTALSEG_WEIGHTS_PATH` or `Config.SEG_WEIGHTS` at their common parent. Preserve their original directory structure. By default, segmentation and inference use the same interpreter. `Config.SEG_PYTHON` also supports an existing separate segmentation environment. Once the dependencies and segmentation models are available locally, single-case inference runs offline.

## Single-volume inference

1. In `config.py`, set only `Config.INPUT_NCCT` to the source file, for example `Path(r"D:\scans\case.nii.gz")`.
2. Run `python infer_one.py`.

Input must be a 3D NCCT NIfTI (`.nii` or `.nii.gz`) containing intensities in HU with a valid affine and physical length units in its header. A patient label, registered CTA and precomputed mask are unnecessary. The script obtains the aortic mask from the NCCT using TotalSegmentator.

![Single-volume inference from NCCT and its aortic mask to a synthetic CTA and a dissection probability.](docs/figures/inference.webp)

*Single-volume inference. Generator B produces the exported CTA. The classifier uses the separate, locally corrected Method 1 CTA together with the NCCT and its aortic mask.*

Each successful run creates a separate folder inside `output/`.

| File | Contents |
|---|---|
| `synthetic_cta.nii.gz` | Float32 synthetic CTA in HU from generator B on the input voxel grid |
| `prediction.csv` | Case ID, probability `p_ad`, binary label and number of usable aortic feature positions out of 24 |
| `preview.png` | Matched NCCT and B-generated CTA slices displayed with the same HU window |
| `aorta.nii.gz` | Automatically generated aortic mask |

The default preview uses 40%, 60% and 80% of the axial depth. Customize `PREVIEW_LEVELS`, `PREVIEW_WINDOW` or `THRESHOLD` in the same Config class. The binary label is 1 when `p_ad >= 0.50`.

## Why two generator checkpoints are included

Both generators predict a center-slice residual from five consecutive NCCT slices. The code adds the predicted HU residual to the center NCCT slice. Within each connected aortic component it smooths the correction toward NCCT plus a training-derived enhancement, using a 2 mm Gaussian and a blending weight that rises to 0.50 over 3 mm. The frozen enhancement is 185.76968067 HU.

| File in `weights/` | Role |
|---|---|
| `B_weights.pt` | Fine-tuned residual U-Net for the delivered synthetic CTA and preview |
| `generator.pt` | Original Method 1 residual U-Net for the temporary CTA used by the classifier |
| `classifier.npz` | ROI imputation, standardization, PCA/whitening and logistic-regression parameters |
| `gain.json` | Frozen reference enhancement in HU |
| `checksums.json` | SHA-256 digests checked when loading the four frozen artifacts |

The classifier samples 24 positions from the original NCCT, the **corrected Method 1 CTA** and the NCCT-derived aortic mask. Its inputs are 144 NCCT grayscale features, 144 synthetic CTA grayscale features and 12 aortic features. The frozen classifier projects these 300 values onto 16 components. The temporary Method 1 CTA is removed after scoring.

## Train from paired NIfTI volumes

Set `Config.DATA` and `Config.LABELS` to the training image root and label CSV. For the original study, these point to the directory containing the official train/val splits and its separate selected_cases.csv. The default layout is:

```text
data/
  selected_cases.csv
  train/
    plain/
    enhance/
  val/
    plain/
    enhance/
```

Each split needs a registered NCCT/CTA pair per case. File names can use the case ID directly or the suffixes `_plain_0000` and `_enhance_0000`. For example, a matched pair is `demo001_plain_0000.nii.gz` and `demo001_enhance_0000.nii.gz`. The CSV columns are `id,patient_group,split,label`; split is `train` or `val`, and label is 0 or 1. Keep patients in a single split. The reference gain-estimation protocol expects one training case per patient.

```bash
python train_generator.py
python train_classifier.py
```

1. **Generators.** Read the paired NIfTI files, check voxel geometry, segment training aortas and extract the same fixed patches for both stages. The base U-Net uses five NCCT slices and the center CTA minus center NCCT as its target. Its default schedule is 16 patches per training case, 256 × 256, batch 4, eight epochs and AdamW at 0.0003. The script logs fixed-slice validation MAE and saves the final base generator. It then fine-tunes B for two epochs at 0.00003. B uses valid-pixel L1 plus 0.25 mm times the in-plane adjacent-voxel residual-error difference per mm, restricted to pairs in the aortic core.

   ![Five-slice residual U-Net training with aortic-core gradient supervision and local aortic correction.](docs/figures/generator-training.webp)

   *Generator training. The aortic-core gradient loss is used to fine-tune B. The mask-guided correction is applied after residual prediction.*

2. **Classifier.** Split training patients into three folds. Fit a base generator on the other folds for each held-out group. Extract classifier training features from held-out NCCT, **uncorrected out-of-fold base U-Net synthetic views** and NCCT-derived masks. Fit ROI imputation, scaling, PCA and ridge-penalized logistic regression on the training patients. Estimate the reference HU enhancement on a fixed subset of training patients. With the original 160 training cases, the gain subset contains 120 cases. At inference, the released protocol uses the locally corrected Method 1 CTA.

   ![Patient-grouped three-fold generator training and the 300-feature classification pipeline.](docs/figures/classifier-training.webp)

   *Classifier training. Each held-out patient's synthetic views come from a generator trained on the other two folds. NCCT, synthetic CTA and aortic ROI features contribute 144, 144 and 12 values, respectively, before PCA whitening and logistic regression.*

3. **Use the new models.** Set `Config.MODEL_SOURCE = "trained"` and run `python infer_one.py`. The training scripts save the two generators, classifier and gain under `training_runs/run01/models/`. Training also saves patient folds, sampling plans, model histories and intermediate caches. Choose a new `Config.OUTPUT` when starting a different experiment.

## Python entry points

| File | Purpose |
|---|---|
| `config.py` | Shared paths, environment selection, sampling, optimization, ROI correction and plotting settings |
| `setup_environment.py` | Install dependencies and prepare third-party segmentation weights |
| `infer_one.py` | Single-volume segmentation, both generator branches, probability and preview |
| `train_generator.py` | Base residual U-Net training and B fine-tuning |
| `train_classifier.py` | Out-of-fold training, enhancement estimation and classification |
| `algorithms.py`, `training.py`, `data_io.py`, `segment_aorta.py` | Network and feature definitions, training routines, NIfTI I/O and segmentation subprocess |

All project-trained weights are included. Image data, case lists, predictions and segmentation model caches are local runtime files.
