"""Generate one synthetic CTA, classify one NCCT volume and render selected axial slices."""

import csv
import gzip
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp
from datetime import datetime
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import algorithms as A
from config import Config as C
from data_io import case_id, device, ensure_mask, read_json, seg_config, sha


def load_generator(path, target, image_branch=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["scale"] != C.SCALE:
        raise ValueError("HU scale differs from the generator checkpoint.")
    if image_branch and checkpoint.get("arm") != "B":
        raise ValueError("The image-output branch requires generator B.")
    net = A.ResidualUNet(checkpoint["width"])
    net.load_state_dict(
        checkpoint["state_dict" if image_branch else "model"], strict=True
    )
    return net.to(target).eval()


def load_models(target):
    folder = C.model_dir()
    if C.MODEL_SOURCE == "frozen":
        checks = read_json(folder / C.DIGESTS)
        for filename in (C.BASE_GENERATOR, C.IMAGE_GENERATOR, C.CLASSIFIER, C.GAIN):
            if sha(folder / filename) != checks[filename]:
                raise IOError(f"Bundled file failed its integrity check: {filename}")
    base = load_generator(folder / C.BASE_GENERATOR, target)
    image = load_generator(folder / C.IMAGE_GENERATOR, target, image_branch=True)
    with np.load(folder / C.CLASSIFIER, allow_pickle=False) as archive:
        head = {name: archive[name] for name in archive.files}
    gain = float(read_json(folder / C.GAIN)["gain_hu"])
    if not np.isfinite(gain):
        raise ValueError("The enhancement gain must be finite.")
    return base, image, head, gain


def score(plain, synthetic, mask, head):
    ct, syn, seg = map(A.FixedViews, (plain, synthetic, mask))
    A.same_native(ct.img, syn.img)
    gray = A.gray_features(A.center_views(ct, C.PLAIN_WINDOW), C.PLAIN_WINDOW)
    enhanced = A.gray_features(A.center_views(syn, C.SYN_WINDOW), C.SYN_WINDOW)
    roi, usable, _ = A.roi_features(ct, seg)
    features = A.augmented(
        np.r_[gray, enhanced][None], roi[None], head["roi_median"], head["roi_keep"]
    )
    if features.shape[1] != head["center"].size or not np.isfinite(features).all():
        raise ValueError("Feature layout is incompatible with the classifier.")
    prob = float(A.predict(head, features).item())
    if not 0.0 <= prob <= 1.0:
        raise ValueError("Invalid dissection probability.")
    return prob, usable


def preview(plain, synthetic, destination, prob):
    if not C.PREVIEW_LEVELS or any(not 0 <= f <= 1 for f in C.PREVIEW_LEVELS):
        raise ValueError("PREVIEW_LEVELS must contain fractions between zero and one.")
    ct, syn = map(A.AxialVolume, (plain, synthetic))
    indices = sorted({round(f * (ct.depth - 1)) for f in C.PREVIEW_LEVELS})
    w, h = C.PREVIEW_PANEL_SIZE
    fig, axes = plt.subplots(
        2, len(indices), figsize=(w * len(indices), h * 2), squeeze=False
    )
    for col, z in enumerate(indices):
        for row, (vol, title) in enumerate(((ct, "NCCT"), (syn, "Synthetic CTA (B)"))):
            ax = axes[row, col]
            ax.imshow(
                vol.planes([z])[0],
                cmap=C.PREVIEW_CMAP,
                origin="lower",
                vmin=C.PREVIEW_WINDOW[0],
                vmax=C.PREVIEW_WINDOW[1],
            )
            ax.set_title(f"{title} | slice {z+1}/{ct.depth}")
            ax.axis("off")
    fig.suptitle(f"Method 1 dissection probability: {prob:.4f}")
    fig.tight_layout()
    fig.savefig(destination, dpi=C.PREVIEW_DPI)
    plt.close(fig)


@torch.inference_mode()
def predict_volume(source, mask, work, output, models, target):
    base, image, head, gain = models
    ct = A.plain_nii(source, work, "ct")
    seg = A.plain_nii(mask, work, "seg")
    method1 = work / C.TEMP_PROB_CTA
    A.generate(ct, seg, work, method1, base, target, gain)
    prob, usable = score(ct, method1, seg, head)
    method1.unlink()
    generated = work / C.TEMP_CTA
    checks, _, _ = A.generate(ct, seg, work, generated, image, target, gain)
    disk = A.AxialVolume(generated)
    for start in range(0, disk.depth, C.CHECK_PLANES):
        zs = np.arange(start, min(start + C.CHECK_PLANES, disk.depth))
        if any(A.plane_digest(im) != checks[z] for z, im in zip(zs, disk.planes(zs))):
            raise IOError("Saved CTA has different voxel values from the prediction.")
    del disk
    preview(ct, generated, output / C.PREVIEW_NAME, prob)
    with generated.open("rb") as src, gzip.open(
        output / C.SYNTHETIC_NAME, "wb", compresslevel=C.GZIP_LEVEL
    ) as dst:
        shutil.copyfileobj(src, dst, 2**20)
    return prob, usable


def main():
    source = Path(C.INPUT_NCCT).expanduser().resolve(strict=True)
    if not source.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("INPUT_NCCT must be one .nii or .nii.gz volume.")
    cid = case_id(source)
    target = device()
    torch.set_num_threads(min(torch.get_num_threads(), C.TORCH_THREADS))
    models = load_models(target)
    root = C.INFERENCE_DIR
    root.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=".pending-", dir=root))
    try:
        mask = ensure_mask(
            "test", cid, source, seg_config(), destination=stage / C.MASK_NAME
        )
        with TemporaryDirectory(dir=stage) as folder:
            prob, usable = predict_volume(
                source, mask, Path(folder), stage, models, target
            )
        with (stage / C.RESULT_NAME).open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["case_id", "p_ad", "label", "valid_roi_positions"])
            writer.writerow([cid, prob, int(prob >= C.THRESHOLD), usable])
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final = root / f"{cid}_{stamp}_{uuid4().hex[:6]}"
        stage.rename(final)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"p_ad={prob:.7f} | label={int(prob >= C.THRESHOLD)} | {final}")
    return final


if __name__ == "__main__":
    main()
