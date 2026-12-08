"""Project configuration. Edit INPUT_NCCT to run the frozen single-volume pipeline."""

from pathlib import Path
import os
import sys


class Config:
    PROJECT = Path(__file__).resolve().parent
    INPUT_NCCT = PROJECT / "input" / "case.nii.gz"
    INFERENCE_DIR = PROJECT / "output"
    DATA = PROJECT / "data"
    LABELS = DATA / "selected_cases.csv"
    PLAIN_FOLDER = "plain"
    CTA_FOLDER = "enhance"
    OUTPUT = PROJECT / "training_runs" / "run01"
    TRAINED = OUTPUT / "models"
    CACHE = OUTPUT / "patches"
    MASKS = OUTPUT / "masks"
    FROZEN = PROJECT / "weights"
    MODEL_SOURCE = "frozen"  # Use "trained" after running both training scripts.
    DEVICE = "auto"  # auto, cuda, cuda:0 or cpu
    SEG_PYTHON = Path(sys.executable)
    SEG_WEIGHTS = Path(
        os.environ.get(
            "TOTALSEG_WEIGHTS_PATH",
            Path.home() / ".totalsegmentator" / "nnunet" / "results",
        )
    )
    SEG_HOME = Path(
        os.environ.get("TOTALSEG_HOME_DIR", Path.home() / ".totalsegmentator")
    )
    SEG_DEVICE = "auto"  # auto, gpu or cpu
    SEG_TASK = "total"
    SEG_ROI = "aorta"
    SEG_IDS = (291, 292, 293, 294, 295, 298)
    SEG_VERSION = "2.18.0"
    SEG_SAVE_WORKERS = 1
    SEG_RUNNER = PROJECT / "segment_aorta.py"
    SEG_MODULE = "totalsegmentator.bin.totalseg_download_weights"
    SETUP_REQUIREMENTS = PROJECT / "requirements.txt"
    TORCH_SPEC = "torch==2.15.0"
    TORCHVISION_SPEC = "torchvision==0.29.2"
    NNUNET_VERSION = "2.8.1"
    TORCH_INDEX_URL = None  # Optional PyTorch wheel index for this machine.

    BASE_GENERATOR = "generator.pt"
    IMAGE_GENERATOR = "B_weights.pt"
    CLASSIFIER = "classifier.npz"
    GAIN = "gain.json"
    DIGESTS = "checksums.json"
    CASES = OUTPUT / "cases.csv"
    SPLIT_TABLE = OUTPUT / "oof_folds.csv"
    PATCH_PLAN = OUTPUT / "patch_plan.csv"
    GAIN_TABLE = OUTPUT / "gain_patients.csv"
    FEATURES = OUTPUT / "train_features"
    CORE_CACHE = OUTPUT / "core_masks"
    TEMP = OUTPUT / "temp"
    HEAD_HISTORY = TRAINED / "classifier_history.csv"
    B_HISTORY = TRAINED / "B_history.csv"
    FOLD_NAME = "generator_fold{fold}"
    HISTORY = "{name}_history.csv"
    CHECKPOINT = "{name}_resume.pt"
    CACHE_FILE = "{split}_{case_index:04d}_{z:05d}.npy"
    MASK_NAME = "aorta.nii.gz"
    SEG_LOG = "segmentation.log"
    MASK_INFO = "mask.json"
    SYNTHETIC_NAME = "synthetic_cta.nii.gz"
    RESULT_NAME = "prediction.csv"
    PREVIEW_NAME = "preview.png"
    TEMP_CTA = "synthetic.nii"
    TEMP_PROB_CTA = "classifier_input.nii"
    TEMP_RAW = "prediction.raw"

    SEED = 2026
    EPOCHS = 8
    B_EPOCHS = 2
    PATCH = 256
    CENTERS = 16
    CENTRAL_CROP_RANGE = (0.35, 0.65)
    BATCH = 4
    INFER_BATCH = 2
    CONTEXT_RADIUS = 2  # Five input slices with the frozen generators.
    INPUT_CHANNELS = 2 * CONTEXT_RADIUS + 1
    NORM_GROUPS = 4
    WIDTH = 16
    LR = 3e-4
    B_LR = 3e-5
    WEIGHT_DECAY = 1e-4
    GRAD_CLIP = 5.0
    CORE_LOSS_MM = 0.25
    CORE_DEPTH_MM = 3.0
    SCALE = 1000.0
    WORKERS = 0
    TORCH_THREADS = 8
    OOF_FOLDS = 3
    LEVELS = (0.20, 0.35, 0.50, 0.65, 0.80)
    GAIN_PARTITIONS = 4
    K, SIDE, MIN_PIX = 24, 160, 16
    NEIGHBOR_MM = 2.0
    PLAIN_WINDOW = (-150.0, 250.0)
    SYN_WINDOW = (-150.0, 550.0)
    HEIGHT_BANDS = 4
    GRAY_HU_CUTS = (-50.0, 20.0, 100.0)
    QUANTILES = (0.10, 0.50, 0.90)
    PCS, RIDGE = 16, 0.1
    STD_FLOOR = 1e-7
    PCA_ABS_TOL, PCA_REL_TOL = 1e-12, 1e-10
    OPT_MAXITER, OPT_FTOL, OPT_GTOL = 500, 1e-12, 1e-8
    CAP, RAMP_MM, SIGMA_MM = 0.50, 3.0, 2.0
    GAUSSIAN_TRUNCATE = 4.0
    GRID_TOL_MM, AFFINE_ATOL, SHEAR_TOL = 0.5, 1e-4, 0.001
    INVALID_HU = -1024.0
    THRESHOLD = 0.50
    PREVIEW_LEVELS = (0.40, 0.60, 0.80)
    PREVIEW_WINDOW = (-150.0, 550.0)
    PREVIEW_DPI = 160
    PREVIEW_PANEL_SIZE = (3.1, 3.0)
    PREVIEW_CMAP = "gray"
    CHECK_PLANES = 8
    GZIP_LEVEL = 1

    @classmethod
    def model_dir(cls):
        if cls.MODEL_SOURCE not in {"frozen", "trained"}:
            raise ValueError("MODEL_SOURCE must be 'frozen' or 'trained'.")
        return cls.FROZEN if cls.MODEL_SOURCE == "frozen" else cls.TRAINED
