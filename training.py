"""Prepare fixed training patches, fit residual generators and train the out-of-fold classifier."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from filelock import FileLock
from config import Config as C
import algorithms as A
from data_io import (
    atomic,
    cases,
    device,
    file_stamp,
    fingerprint,
    mask_path,
    read_json,
    save_csv,
    sha,
    unpack_volumes,
    write_json,
)


def select_levels(depth):
    return sorted(set(round(f * (depth - 1)) for f in C.LEVELS))


def patch_plan(frame):
    entries = []
    for i, r in enumerate(frame.sort_values("case_id").itertuples(index=False)):
        ct = A.AxialVolume(r.plain_path)
        w, h, d = map(int, ct.ras_shape)
        rng = np.random.default_rng(np.random.SeedSequence([C.SEED, i]))
        train = r.split == "train"

        def start(n, central):
            hi = max(0, n - C.PATCH)
            return (
                int(
                    np.clip(
                        round(n * rng.uniform(*C.CENTRAL_CROP_RANGE) - C.PATCH / 2),
                        0,
                        hi,
                    )
                )
                if central
                else int(rng.integers(hi + 1))
            )

        if train:
            bounds = np.linspace(0, d, min(d, C.CENTERS) + 1, dtype=int)
            zs = [int(rng.integers(a, b)) for a, b in zip(bounds[:-1], bounds[1:])]
        else:
            zs = select_levels(d)
        group = []
        for j, z in enumerate(zs):
            group.append(
                dict(
                    case_id=r.case_id,
                    split=r.split,
                    z_index=z,
                    y0=start(h, j % 2 == 0) if train else 0,
                    x0=start(w, j % 2 == 0) if train else 0,
                    h=min(h, C.PATCH) if train else h,
                    w=min(w, C.PATCH) if train else w,
                    file=C.CACHE_FILE.format(split=r.split, case_index=i, z=z),
                )
            )
        entries.extend(reversed(group) if ct.flipped_z else group)
    return pd.DataFrame(entries)


def prepare_patches(frame):
    plan = patch_plan(frame)
    source = [
        (
            r.case_id,
            r.patient_group,
            r.label,
            file_stamp(r.plain_path),
            file_stamp(r.cta_path),
        )
        for r in frame.itertuples()
    ]
    cache = (
        C.CACHE
        / fingerprint(
            [
                source,
                C.PATCH,
                C.SEED,
                C.CENTERS,
                C.LEVELS,
                C.CENTRAL_CROP_RANGE,
                C.CONTEXT_RADIUS,
            ]
        )[:18]
    )
    cache.mkdir(parents=True, exist_ok=True)
    lookup = frame.set_index("case_id")
    for i, (cid, g) in enumerate(plan.groupby("case_id", sort=False), 1):
        pending = [r for r in g.itertuples() if not (cache / r.file).is_file()]
        if pending:
            r = lookup.loc[cid]
            with unpack_volumes(r.plain_path, r.cta_path) as paths:
                ct, gt = map(A.AxialVolume, paths)
                for item in pending:
                    z = item.z_index
                    slab = ct.planes(
                        np.clip(
                            z + np.arange(-C.CONTEXT_RADIUS, C.CONTEXT_RADIUS + 1),
                            0,
                            ct.depth - 1,
                        )
                    )
                    block = np.concatenate((slab, gt.planes([z])))[
                        :, item.y0 : item.y0 + item.h, item.x0 : item.x0 + item.w
                    ]
                    with atomic(cache / item.file) as tmp:
                        np.save(tmp, block, allow_pickle=False)
                del ct, gt
        if i % 10 == 0:
            print(f"Cached {i}/{len(frame)} cases", flush=True)
    plan["cache_id"] = cache.name
    save_csv(C.PATCH_PLAN, plan)
    return plan


class Patches(Dataset):
    def __init__(self, rows):
        self.rows = list(rows.itertuples(index=False))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        a = np.load(C.CACHE / r.cache_id / r.file, allow_pickle=False)
        good = np.isfinite(a).all(axis=0)
        target = np.subtract(
            a[C.INPUT_CHANNELS],
            a[C.CONTEXT_RADIUS],
            out=np.zeros_like(a[C.INPUT_CHANNELS]),
            where=good,
        )
        x = torch.from_numpy(
            np.ascontiguousarray(
                np.where(np.isfinite(a[: C.INPUT_CHANNELS]), a[: C.INPUT_CHANNELS], 0.0)
                / C.SCALE
            )
        )
        y = torch.from_numpy(target[None] / C.SCALE)
        m = torch.from_numpy(good[None])
        pad = (0, C.PATCH - x.shape[-1], 0, C.PATCH - x.shape[-2])
        return (
            tuple(F.pad(t, pad, value=0) for t in (x, y, m)) if any(pad) else (x, y, m)
        )


@torch.inference_mode()
def fixed_val(net, rows, dev):
    net.eval()
    per_case = []
    for _, g in rows.groupby("case_id"):
        ae = n = 0
        for r in g.itertuples():
            a = np.load(C.CACHE / r.cache_id / r.file, allow_pickle=False)
            x = torch.from_numpy(
                np.where(np.isfinite(a[: C.INPUT_CHANNELS]), a[: C.INPUT_CHANNELS], 0.0)
                / C.SCALE
            )[None].to(dev)
            im = a[C.CONTEXT_RADIUS] + C.SCALE * net(x)[0, 0].cpu().numpy()
            ok = np.isfinite(a[C.CONTEXT_RADIUS]) & np.isfinite(a[C.INPUT_CHANNELS])
            ae += np.abs(im[ok] - a[C.INPUT_CHANNELS][ok]).sum(dtype=np.float64)
            n += int(ok.sum())
        if not n:
            raise ValueError("No finite validation voxels in this case.")
        per_case.append(ae / n)
    return float(np.mean(per_case))


def save_torch(path, obj):
    with atomic(path) as tmp:
        torch.save(obj, tmp)


def load_net(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["scale"] != C.SCALE:
        raise ValueError("HU scale differs from the checkpoint.")
    net = A.ResidualUNet(ck["width"])
    net.load_state_dict(ck["model"], strict=True)
    return net.to(dev).eval()


def train_net(train, val, name, seed):
    folder = C.TRAINED
    folder.mkdir(parents=True, exist_ok=True)
    signature = fingerprint(
        [
            train[["case_id", "file", "cache_id"]].values.tolist(),
            C.PATCH,
            C.BATCH,
            C.EPOCHS,
            C.LR,
            C.WIDTH,
            C.SCALE,
            C.WEIGHT_DECAY,
            C.GRAD_CLIP,
            C.SEED,
            seed,
            str(device()),
            str(torch.__version__),
            sha(Path(__file__)),
            sha(Path(A.__file__)),
        ]
    )
    with FileLock(str(folder / name) + ".lock"):
        torch.manual_seed(seed)
        dev = device()
        net = A.ResidualUNet(C.WIDTH).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
        log = []
        ckpt = folder / C.CHECKPOINT.format(name=name)
        if ckpt.exists():
            s = torch.load(ckpt, map_location="cpu", weights_only=True)
            if s["signature"] != signature:
                raise ValueError(
                    f"Incompatible checkpoint {ckpt}. Select a new Config.OUTPUT."
                )
            net.load_state_dict(s["model"])
            opt.load_state_dict(s["optimizer"])
            log = s["history"]
        ds = Patches(train)
        for epoch in range(len(log) + 1, C.EPOCHS + 1):
            net.train()
            loader = DataLoader(
                ds,
                batch_size=C.BATCH,
                shuffle=True,
                num_workers=C.WORKERS,
                generator=torch.Generator().manual_seed(C.SEED + epoch),
            )
            ae = n = 0
            for x, y, m in loader:
                count = int(m.sum())
                if not count:
                    continue
                x, y, m = [t.to(dev) for t in (x, y, m)]
                opt.zero_grad(set_to_none=True)
                loss = (net(x) - y).abs().masked_fill(~m, 0.0).sum() / count
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), C.GRAD_CLIP, error_if_nonfinite=True
                )
                opt.step()
                ae += loss.item() * count * C.SCALE
                n += count
            if not n:
                raise ValueError("No valid training voxels in this epoch.")
            row = dict(epoch=epoch, train_mae_hu=ae / n)
            if val is not None:
                row["val_mae_hu"] = fixed_val(net, val, dev)
            log.append(row)
            save_torch(
                ckpt,
                dict(
                    signature=signature,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    history=log,
                ),
            )
            print(name, row, flush=True)
        save_csv(folder / C.HISTORY.format(name=name), log)
        save_torch(
            folder / (name + ".pt"),
            dict(model=net.cpu().state_dict(), width=C.WIDTH, scale=C.SCALE),
        )
    return pd.DataFrame(log)


def split_oof(frame):
    train = frame.loc[frame.split == "train"].sort_values("case_id").copy()
    patients = train.groupby("patient_group").label.mean().sort_index()
    rng = np.random.default_rng(C.SEED)
    fold = {}
    for _, group in patients.groupby(
        np.where(
            patients == 0, "negative", np.where(patients == 1, "positive", "mixed")
        )
    ):
        for i, p in enumerate(rng.permutation(group.index.to_numpy())):
            fold[p] = i % C.OOF_FOLDS
    train["fold"] = train.patient_group.map(fold)
    if train.fold.nunique() != C.OOF_FOLDS:
        raise ValueError("Too few training patients for the requested folds.")
    return train


def train_oof(frame, plan):
    train = split_oof(frame)
    save_csv(C.SPLIT_TABLE, train[["case_id", "patient_group", "fold"]])
    histories = []
    for k in range(C.OOF_FOLDS):
        fit, held = train[train.fold != k], train[train.fold == k]
        if set(fit.patient_group) & set(held.patient_group):
            raise ValueError("Patient overlap in a held-out fold.")
        rows = plan[plan.case_id.isin(fit.case_id)]
        histories.append(
            train_net(rows, None, C.FOLD_NAME.format(fold=k), C.SEED + k).assign(fold=k)
        )
    return pd.concat(histories, ignore_index=True)


def gain_cases(frame):
    """Select the final three of four shuffled partitions within each training class."""
    train = frame[frame.split == "train"].sort_values("case_id")
    if train.patient_group.duplicated().any():
        raise ValueError(
            "The reference gain protocol requires one training case per patient."
        )
    rng = np.random.default_rng(C.SEED)
    ids = []
    for y in (0, 1):
        group = train.loc[train.label == y, "case_id"].to_numpy()
        ids.extend(
            np.concatenate(
                np.array_split(rng.permutation(group), C.GAIN_PARTITIONS)[1:]
            )
        )
    return train[train.case_id.isin(ids)]


def fit_gain(frame):
    rows = []
    for r in gain_cases(frame).itertuples():
        with unpack_volumes(
            r.plain_path, r.cta_path, mask_path("train", r.case_id)
        ) as paths:
            ct, gt, seg = map(A.AxialVolume, paths)
            A.corner_gap(ct, gt)
            A.corner_gap(ct, seg)
            total = n = 0
            for z in select_levels(ct.depth):
                a, b, m = [v.planes([z])[0] for v in (ct, gt, seg)]
                if not np.isin(m, [0, 1]).all():
                    raise ValueError("Expected a binary aortic mask.")
                valid = (m == 1) & np.isfinite(a) & np.isfinite(b)
                total += np.sum(b[valid].astype(float) - a[valid].astype(float))
                n += int(valid.sum())
            rows.append(
                dict(case_id=r.case_id, n=n, gain_hu=total / n if n else np.nan)
            )
            del ct, gt, seg
    table = pd.DataFrame(rows)
    gain = float(table.gain_hu.median())
    if not np.isfinite(gain):
        raise ValueError("No finite training enhancement estimates.")
    save_csv(C.GAIN_TABLE, table)
    write_json(C.TRAINED / C.GAIN, dict(gain_hu=gain))
    return gain, table


@torch.inference_mode()
def synthetic_views(vol, net, dev):
    # Evaluate three centers together and retain the middle float16 classifier view.
    w, h, d = vol.ras_shape
    sx, sy, sz = np.linalg.norm(vol.affine_mm[:3, :3], axis=0)
    offset = max(1, round(C.NEIGHBOR_MM / sz))
    pitch = max(w * sx, h * sy) / C.SIDE
    hw = tuple(max(1, min(C.SIDE, round(t))) for t in (h * sy / pitch, w * sx / pitch))
    rect = tuple((C.SIDE - n) // 2 for n in hw)
    out = []
    for z in np.floor((np.arange(C.K) + 0.5) * d / C.K).astype(int):
        points = np.clip(z + np.array([-offset, 0, offset]), 0, d - 1)
        neighbors = np.clip(
            points[:, None] + np.arange(-C.CONTEXT_RADIUS, C.CONTEXT_RADIUS + 1),
            0,
            d - 1,
        )
        layers, inv = np.unique(neighbors, return_inverse=True)
        raw = vol.planes(layers)[inv.reshape(len(points), C.INPUT_CHANNELS)]
        x = np.ascontiguousarray(
            np.where(np.isfinite(raw), raw, 0.0) / C.SCALE, dtype="f4"
        )
        delta = net(torch.from_numpy(x).to(dev))[:, 0].cpu().numpy()
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite out-of-fold prediction.")
        out.append(
            A.fit_view(
                raw[:, C.CONTEXT_RADIUS] + C.SCALE * delta, C.SYN_WINDOW, hw, rect
            )[1]
        )
    return np.stack(out)


def fit_head(frame):
    train = split_oof(frame)
    declared = pd.read_csv(C.SPLIT_TABLE, dtype={"case_id": str, "patient_group": str})
    cols = ["case_id", "patient_group", "fold"]
    if not train[cols].reset_index(drop=True).equals(declared[cols]):
        raise ValueError(
            "The stored fold assignments differ from this training cohort."
        )
    rows = []
    for k in range(C.OOF_FOLDS):
        ck = C.TRAINED / (C.FOLD_NAME.format(fold=k) + ".pt")
        net = load_net(ck, device())
        model_hash = sha(ck)
        for r in train[train.fold == k].itertuples():
            mask = mask_path("train", r.case_id)
            sig = fingerprint(
                [
                    model_hash,
                    file_stamp(r.plain_path),
                    sha(mask),
                    C.K,
                    C.SIDE,
                    C.NEIGHBOR_MM,
                    C.PLAIN_WINDOW,
                    C.SYN_WINDOW,
                    C.MIN_PIX,
                    C.HEIGHT_BANDS,
                    C.GRAY_HU_CUTS,
                    C.QUANTILES,
                    sha(Path(A.__file__)),
                    sha(Path(__file__)),
                ]
            )
            cp = C.FEATURES / f"{sig}.npz"
            if not cp.exists():
                with unpack_volumes(r.plain_path, mask) as paths:
                    v, m = map(A.AxialVolume, paths)
                    gray = A.gray_features(
                        A.center_views(v, C.PLAIN_WINDOW), C.PLAIN_WINDOW
                    )
                    syn = A.gray_features(
                        synthetic_views(v, net, device()), C.SYN_WINDOW
                    )
                    roi, usable, _ = A.roi_features(v, m)
                    del v, m
                with atomic(cp) as tmp:
                    np.savez(tmp, x=np.r_[gray, syn], roi=roi, usable=usable)
            rows.append((r.case_id, r.label, cp))
    x, roi, y = [], [], []
    for cid, target, cp in sorted(rows):
        with np.load(cp, allow_pickle=False) as obj:
            x.append(obj["x"])
            roi.append(obj["roi"])
        y.append(target)
    roi = np.stack(roi)
    med, keep = A.roi_medians(roi)
    design = A.augmented(np.stack(x), roi, med, keep)
    history = []
    probe = A.fit_probe(design, y, history)
    names = [
        f"band_{i+1}_{n}"
        for i in range(C.HEIGHT_BANDS)
        for n in ("area_p90_mm2", "hu_median", "hu_p90_p10")
    ]
    with atomic(C.TRAINED / C.CLASSIFIER) as tmp:
        np.savez(tmp, **probe, roi_median=med, roi_keep=keep, roi_names=names)
    log = pd.DataFrame({"iteration": range(len(history)), "penalized_bce": history})
    save_csv(C.HEAD_HISTORY, log)
    return log
