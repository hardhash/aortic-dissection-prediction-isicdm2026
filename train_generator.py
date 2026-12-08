"""Train the baseline generator and fine-tune image generator B on the paired training cases."""

from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt
from torch.nn import functional as F
from torch.utils.data import DataLoader

import algorithms as A
from config import Config as C
from data_io import (
    atomic,
    device,
    ensure_mask,
    file_stamp,
    fingerprint,
    mask_path,
    prepare_cases,
    save_csv,
    seg_config,
    sha,
    unpack_volumes,
)
from training import Patches, load_net, prepare_patches, save_torch, train_net


def cache_core_masks(frame, train_patches):
    """Align training masks to the same crop coordinates used by the base U-Net."""
    records = train_patches.sort_values(["case_id", "z_index"]).copy()
    cases = frame.set_index("case_id")
    core_files, spacings = {}, {}
    for cid, patches in records.groupby("case_id", sort=False):
        plain = cases.loc[cid, "plain_path"]
        mask = mask_path("train", cid)
        signature = fingerprint(
            [sha(mask), file_stamp(plain), C.CORE_DEPTH_MM, patches.iloc[0].cache_id]
        )
        cache = C.CORE_CACHE / signature
        with unpack_volumes(plain, mask) as paths:
            ct, seg = map(A.AxialVolume, paths)
            A.corner_gap(ct, seg)
            axes = ct.affine_mm[:3, :2]
            sx, sy = np.linalg.norm(axes, axis=0)
            if (
                ct.img.header.get_xyzt_units()[0] not in ("mm", "meter", "micron")
                or min(sx, sy) <= 0
                or abs(axes[:, 0] @ axes[:, 1] / (sx * sy)) >= C.SHEAR_TOL
            ):
                raise ValueError(
                    "Invalid physical spacing or orientation for in-plane gradients."
                )
            spacings[cid] = (sy, sx)
            for row in patches.itertuples():
                dest = cache / row.file
                if not dest.is_file():
                    plane = seg.planes([row.z_index])[0]
                    roi = plane[row.y0 : row.y0 + row.h, row.x0 : row.x0 + row.w]
                    if roi.shape != (row.h, row.w) or not np.isin(roi, (0, 1)).all():
                        raise ValueError(f"Invalid aortic mask crop: {row.file}")
                    inner = binary_erosion(roi, structure=np.ones((3, 3), bool))
                    core = inner & (
                        distance_transform_edt(inner, sampling=(sy, sx))
                        >= C.CORE_DEPTH_MM
                    )
                    with atomic(dest) as tmp:
                        np.save(tmp, core, allow_pickle=False)
                core_files[row.file] = dest
            del ct, seg
    return records, core_files, spacings


class CorePatches(Patches):
    def __init__(self, records, files, spacings):
        super().__init__(records)
        self.files = files
        self.spacings = spacings

    def __getitem__(self, index):
        x, y, valid = super().__getitem__(index)
        row = self.rows[index]
        core = torch.from_numpy(np.load(self.files[row.file], allow_pickle=False))[None]
        core = F.pad(core, (0, C.PATCH - row.w, 0, C.PATCH - row.h)) & valid
        return (
            x,
            y,
            valid,
            core,
            torch.tensor(self.spacings[row.case_id], dtype=torch.float32),
        )


def core_gradient_error(error, core, spacing):
    y_pairs = core[:, :, 1:, :] & core[:, :, :-1, :]
    x_pairs = core[:, :, :, 1:] & core[:, :, :, :-1]
    dy = error.diff(dim=2).abs() / spacing[:, 0, None, None, None]
    dx = error.diff(dim=3).abs() / spacing[:, 1, None, None, None]
    total = dy.masked_fill(~y_pairs, 0).sum() + dx.masked_fill(~x_pairs, 0).sum()
    return total, y_pairs.sum() + x_pairs.sum()


def fine_tune_b(frame, patches):
    records, masks, spacing = cache_core_masks(frame, patches)
    dataset = CorePatches(records, masks, spacing)
    target = device()
    net = load_net(C.TRAINED / C.BASE_GENERATOR, target)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=C.B_LR, weight_decay=C.WEIGHT_DECAY
    )
    history = []
    for epoch in range(1, C.B_EPOCHS + 1):
        net.train()
        loader = DataLoader(
            dataset,
            batch_size=C.BATCH,
            shuffle=True,
            num_workers=C.WORKERS,
            generator=torch.Generator().manual_seed(C.SEED + epoch),
        )
        totals = np.zeros(4, dtype=np.float64)
        for batch in loader:
            x, y, valid, core, sp = (t.to(target) for t in batch)
            optimizer.zero_grad(set_to_none=True)
            error = net(x) - y
            absolute = error.abs().masked_fill(~valid, 0).sum()
            count = valid.sum()
            gradient, pairs = core_gradient_error(error, core, sp)
            loss = absolute / count.clamp_min(
                1
            ) + C.CORE_LOSS_MM * gradient / pairs.clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), C.GRAD_CLIP, error_if_nonfinite=True
            )
            optimizer.step()
            totals += [v.detach().item() for v in (absolute, count, gradient, pairs)]
        ae, nv, edge, ne = totals
        if not nv or not ne:
            raise ValueError(
                "Fine-tuning requires finite voxels and at least one pair inside the aortic core."
            )
        history.append(
            dict(
                epoch=epoch,
                mae_hu=ae * C.SCALE / nv,
                core_mae_hu_mm=edge * C.SCALE / ne,
            )
        )
        print(history[-1], flush=True)
    save_torch(
        C.TRAINED / C.IMAGE_GENERATOR,
        dict(arm="B", width=C.WIDTH, scale=C.SCALE, state_dict=net.cpu().state_dict()),
    )
    save_csv(C.B_HISTORY, history)


def main():
    torch.set_num_threads(min(torch.get_num_threads(), C.TORCH_THREADS))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    frame = prepare_cases()
    segments = seg_config()
    for row in frame.loc[frame.split.eq("train")].itertuples():
        ensure_mask("train", row.case_id, row.plain_path, segments)
    patches = prepare_patches(frame)
    train = patches.loc[patches.split.eq("train")]
    val = patches.loc[patches.split.eq("val")]
    train_net(train, val, Path(C.BASE_GENERATOR).stem, C.SEED)
    fine_tune_b(frame, train)


if __name__ == "__main__":
    main()
