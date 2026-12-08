"""Frozen synthesis and classification algorithms. Plane arrays use (z, y, x) order."""

from pathlib import Path
import gc
import gzip
import hashlib
import numpy as np
import nibabel as nib
import shutil
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
    label,
    find_objects,
)
from scipy.optimize import minimize
from scipy.special import expit
from config import Config as CFG

K, SIDE, MIN_PIX = CFG.K, CFG.SIDE, CFG.MIN_PIX
PCS, RIDGE = CFG.PCS, CFG.RIDGE
PLAIN_WINDOW, SYN_WINDOW = CFG.PLAIN_WINDOW, CFG.SYN_WINDOW
CAP, RAMP_MM, SIGMA_MM = CFG.CAP, CFG.RAMP_MM, CFG.SIGMA_MM
BATCH, SCALE = CFG.INFER_BATCH, CFG.SCALE


def checked(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


class AxialVolume:
    def __init__(self, path):
        self.img = nib.load(str(path), keep_file_open=True)
        if len(self.img.shape) != 3:
            raise ValueError(f"Expected a 3D NIfTI volume: {path}")
        self.ornt = nib.orientations.io_orientation(self.img.affine)
        self.z_axis = int(np.flatnonzero(self.ornt[:, 0] == 2)[0])
        self.flipped_z = self.ornt[self.z_axis, 1] < 0
        shape = np.asarray(self.img.shape)
        self.ras_shape = tuple(shape[np.argsort(self.ornt[:, 0])])
        self.depth = self.ras_shape[2]
        unit = self.img.header.get_xyzt_units()[0]
        scale = {"mm": 1.0, "meter": 1000.0, "micron": 0.001, "unknown": 1.0}[unit]
        self.affine_mm = self.img.affine @ nib.orientations.inv_ornt_aff(
            self.ornt, shape
        )
        self.affine_mm[:3] *= scale

    def planes(self, zs):
        zs = np.asarray(zs, dtype=int)
        if zs.ndim != 1 or not len(zs) or np.any(zs < 0) or np.any(zs >= self.depth):
            raise IndexError("Slice index out of range.")
        lo, hi = int(zs.min()), int(zs.max())
        start, end = (
            (self.depth - 1 - hi, self.depth - lo) if self.flipped_z else (lo, hi + 1)
        )
        block = [slice(None)] * 3
        block[self.z_axis] = slice(start, end)
        raw = np.asarray(self.img.dataobj[tuple(block)], dtype=np.float32)
        # Preserve acquisition planes by permuting and flipping axes without interpolation.
        oriented = nib.orientations.apply_orientation(raw, self.ornt).transpose(2, 1, 0)
        return np.ascontiguousarray(oriented[zs - lo])


class FixedViews(AxialVolume):
    def __init__(self, path):
        super().__init__(path)
        positions = np.floor((np.arange(K) + 0.5) * self.depth / K).astype(int)
        self.selected = {
            z: super(FixedViews, self).planes([z])[0]
            for z in sorted(set(positions), reverse=bool(self.flipped_z))
        }

    def planes(self, zs):
        return np.stack([self.selected[z] for z in zs])


def same_native(src, dst):
    if src.shape != dst.shape or not np.allclose(
        src.affine, dst.affine, rtol=0, atol=CFG.AFFINE_ATOL
    ):
        raise ValueError("Output grid differs from the input.")
    if src.header.get_xyzt_units() != dst.header.get_xyzt_units():
        raise ValueError("Output spatial units differ from the input.")
    for form in ("qform", "sform"):
        a, ac = getattr(src, "get_" + form)(coded=True)
        b, bc = getattr(dst, "get_" + form)(coded=True)
        if ac != bc or (ac and not np.allclose(a, b, atol=CFG.AFFINE_ATOL, rtol=0)):
            raise ValueError(f"Output {form} differs from the input.")
    if dst.get_data_dtype().kind != "f" or dst.get_data_dtype().itemsize != 4:
        raise ValueError("Expected float32 output voxels.")
    if dst.dataobj.slope != 1 or dst.dataobj.inter != 0:
        raise ValueError("Unexpected HU slope or intercept.")


def corner_gap(ref, other):
    if ref.ras_shape != other.ras_shape:
        raise ValueError("RAS grid dimensions differ.")
    corners = np.indices((2, 2, 2)).reshape(3, -1).T * (np.array(ref.ras_shape) - 1)
    delta = nib.affines.apply_affine(ref.affine_mm, corners) - nib.affines.apply_affine(
        other.affine_mm, corners
    )
    gap = float(np.linalg.norm(delta, axis=1).max())
    if not np.isfinite(gap) or gap > CFG.GRID_TOL_MM:
        raise ValueError(f"Grid corner mismatch: {gap:.4f} mm.")
    return gap


def conv_block(n_in, n_out):
    layers = []
    for channels in (n_in, n_out):
        layers.extend(
            [
                nn.Conv2d(channels, n_out, 3, padding=1, bias=False),
                nn.GroupNorm(CFG.NORM_GROUPS, n_out),
                nn.SiLU(inplace=True),
            ]
        )
    return nn.Sequential(*layers)


class ResidualUNet(nn.Module):
    def __init__(self, w=CFG.WIDTH):
        super().__init__()
        self.enc1 = conv_block(CFG.INPUT_CHANNELS, w)
        self.enc2 = conv_block(w, 2 * w)
        self.enc3 = conv_block(2 * w, 4 * w)
        self.bridge = conv_block(4 * w, 8 * w)
        self.dec3 = conv_block(12 * w, 4 * w)
        self.dec2 = conv_block(6 * w, 2 * w)
        self.dec1 = conv_block(3 * w, w)
        self.head = nn.Conv2d(w, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        p = F.max_pool2d
        a = self.enc1(x)
        b = self.enc2(p(a, 2))
        c = self.enc3(p(b, 2))
        y = self.bridge(p(c, 2))
        for skip, block in ((c, self.dec3), (b, self.dec2), (a, self.dec1)):
            y = F.interpolate(
                y, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            y = block(torch.cat((y, skip), dim=1))
        return self.head(y)


def pool_height(views):
    return np.concatenate(
        [g.mean(axis=0) for g in np.array_split(views, CFG.HEIGHT_BANDS, axis=0)]
    ).astype(np.float32)


def gray_features(centers, window):
    low_hu, high_hu = window
    slices = centers.astype(np.float32) * (high_hu - low_hu) + low_hu
    _, h, w = slices.shape
    y0, y1 = h // 4, (3 * h + 3) // 4
    x0, x1 = w // 4, (3 * w + 3) // 4
    feats = []
    for block in np.array_split(slices[:, y0:y1, x0:x1], 2, axis=1):
        for region in np.array_split(block, 2, axis=2):
            x = region.reshape(K, -1)
            q = np.quantile(x, CFG.QUANTILES, axis=1).T
            fractions = np.stack(
                [
                    ((x >= low) & (x < high)).mean(1)
                    for low, high in zip(
                        (low_hu - 1, *CFG.GRAY_HU_CUTS),
                        (*CFG.GRAY_HU_CUTS, high_hu + 1),
                    )
                ],
                axis=1,
            )
            feats.append(np.column_stack([x.mean(1), x.std(1), q, fractions]))
    return pool_height(np.concatenate(feats, axis=1))


def center_views(vol, window):
    w, h, depth = vol.ras_shape
    sx, sy, _ = np.linalg.norm(vol.affine_mm[:3, :3], axis=0)
    if not np.isfinite([sx, sy]).all() or min(sx, sy) <= 0:
        raise ValueError("Invalid in-plane spacing.")
    pitch = max(sx * w, sy * h) / SIDE
    oh, ow = [
        max(1, min(SIDE, int(round(n)))) for n in (sy * h / pitch, sx * w / pitch)
    ]
    top, left = (SIDE - oh) // 2, (SIDE - ow) // 2
    zs = np.floor((np.arange(K) + 0.5) * depth / K).astype(int)
    result = np.zeros((K, SIDE, SIDE), dtype=np.float16)
    lo, hi = window
    for z in np.unique(zs):
        im = vol.planes([int(z)])[0]
        if not np.isfinite(im).any():
            raise ValueError(f"No finite values at classification slice {z}.")
        a = np.clip((np.where(np.isfinite(im), im, lo) - lo) / (hi - lo), 0.0, 1.0)
        tensor = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None, None]
        patch = F.interpolate(
            tensor, size=(oh, ow), mode="bilinear", align_corners=False, antialias=True
        )[0, 0].numpy()
        result[zs == z, top : top + oh, left : left + ow] = patch.astype(np.float16)
    return result


def roi_features(ct, mask):
    gap = corner_gap(ct, mask)
    if ct.img.header.get_xyzt_units()[0] not in ("mm", "meter", "micron"):
        raise ValueError(
            "Physical units (mm, meter or micron) are required to measure area."
        )
    area = float(np.linalg.norm(np.cross(ct.affine_mm[:3, 0], ct.affine_mm[:3, 1])))
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Invalid voxel area.")
    zs = np.floor((np.arange(K) + 0.5) * ct.depth / K).astype(int)
    stats = np.full((K, 3), np.nan)
    for i, z in enumerate(zs):
        im = ct.planes([int(z)])[0]
        seg = mask.planes([int(z)])[0]
        if not np.isin(seg, [0, 1]).all():
            raise ValueError("Expected a binary aortic mask.")
        fg = seg.astype(bool)
        vals = im[fg & np.isfinite(im)]
        if vals.size >= MIN_PIX:
            a, m, b = np.quantile(np.clip(vals, *PLAIN_WINDOW), CFG.QUANTILES)
            stats[i] = (np.count_nonzero(fg) * area, m, b - a)
    out = []
    valid = np.isfinite(stats[:, 0])
    for block in np.array_split(np.arange(K), CFG.HEIGHT_BANDS):
        good = block[valid[block]]
        if len(good):
            out.extend(
                [
                    np.quantile(stats[good, 0], CFG.QUANTILES[-1]),
                    np.median(stats[good, 1]),
                    np.median(stats[good, 2]),
                ]
            )
        else:
            out.extend([np.nan] * 3)
    return np.asarray(out), int(valid.sum()), gap


def predict(model, x):
    z = (np.asarray(x, dtype=np.float64) - model["center"]) / model["scale"]
    z = (z @ model["components"].T) / model["pc_scale"]
    return expit(z @ model["coef"] + model["intercept"])


def augmented(gray_values, roi_values, med, keep):
    local = np.where(np.isfinite(roi_values), roi_values, med)
    local[:, ~keep] = 0.0
    return np.column_stack([gray_values, local])


def smooth_blend(ct, unet, mask, spacing, gain):
    inner = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    weight = CAP * np.clip(
        distance_transform_edt(inner, sampling=spacing) / RAMP_MM, 0.0, 1.0
    )
    support = mask & np.isfinite(ct) & np.isfinite(unet)
    active = support & (weight > 0)
    out = unet.copy()
    if not active.any():
        return out, active
    components, _ = label(mask, structure=np.ones((3, 3), dtype=bool))
    sigma_px = tuple(SIGMA_MM / s for s in spacing)
    for component, box in enumerate(find_objects(components), 1):
        here = components[box] == component
        dest = active[box] & here
        if not dest.any():
            continue
        source = support[box] & here
        delta = np.zeros(source.shape, dtype=np.float64)
        base = unet[box]
        delta[source] = ct[box][source].astype(np.float64) + gain - base[source]
        kernel = dict(
            sigma=sigma_px, mode="constant", cval=0.0, truncate=CFG.GAUSSIAN_TRUNCATE
        )
        norm = gaussian_filter(source.astype(np.float64), **kernel)[dest]
        checked(
            np.isfinite(norm).all() and (norm > 0).all(),
            "Invalid Gaussian normalization.",
        )
        local = gaussian_filter(delta, **kernel)[dest] / norm
        patch = out[box]
        patch[dest] = base[dest] + weight[box][dest] * local
    return out, active


def plain_nii(source, tmp, name):
    source = Path(source)
    if source.name.lower().endswith(".nii.gz"):
        dest = tmp / f"{name}.nii"
        with gzip.open(source, "rb") as src, dest.open("wb") as out:
            shutil.copyfileobj(src, out, length=2**20)
        return dest
    if source.suffix.lower() == ".nii":
        return source
    raise ValueError(f"Expected a .nii or .nii.gz input: {source}")


@torch.inference_mode()
def generate(ct_path, mask_path, tmp, saved, net, device, gain):
    ct = AxialVolume(ct_path)
    if min(ct.ras_shape[:2]) < 8:
        raise ValueError("The input is too small for three downsampling stages.")
    mask = AxialVolume(mask_path)
    corner_gap(ct, mask)
    axes = ct.affine_mm[:3, :2]
    sx, sy = np.linalg.norm(axes, axis=0)
    if (
        not np.isfinite([sx, sy]).all()
        or min(sx, sy) <= 0
        or abs(axes[:, 0] @ axes[:, 1] / (sx * sy)) >= CFG.SHEAR_TOL
    ):
        raise ValueError("Invalid in-plane spacing or axes.")
    native = ct.img
    active_voxels = 0
    raw = np.memmap(
        tmp / CFG.TEMP_RAW, mode="w+", dtype=np.float32, shape=native.shape, order="F"
    )
    planes = nib.orientations.apply_orientation(raw, ct.ornt).transpose(2, 1, 0)
    if not np.shares_memory(raw, planes) or planes.shape != tuple(
        reversed(ct.ras_shape)
    ):
        raise ValueError("Cannot map axial predictions onto the native grid.")
    invalid = 0
    # Hash each plane to verify the saved voxel values.
    checks = []
    for start in range(0, ct.depth, BATCH):
        zs = np.arange(start, min(start + BATCH, ct.depth))
        slab = np.clip(
            zs[:, None] + np.arange(-CFG.CONTEXT_RADIUS, CFG.CONTEXT_RADIUS + 1),
            0,
            ct.depth - 1,
        )
        block = ct.planes(np.arange(slab.min(), slab.max() + 1))
        stack = block[slab - slab.min()]
        center = stack[:, CFG.CONTEXT_RADIUS]
        x = np.ascontiguousarray(
            np.where(np.isfinite(stack), stack, 0.0) / SCALE, dtype=np.float32
        )
        delta = net(torch.from_numpy(x).to(device))[:, 0].cpu().numpy()
        if not np.isfinite(delta).all():
            raise FloatingPointError("Non-finite generator output.")
        pred = np.where(
            np.isfinite(center), center + SCALE * delta, CFG.INVALID_HU
        ).astype(np.float32)
        if not np.isfinite(pred).all():
            raise FloatingPointError("Non-finite rescaled HU prediction.")
        invalid += int((~np.isfinite(center)).sum())
        for j, seg in enumerate(mask.planes(zs)):
            if not np.isin(seg, [0, 1]).all():
                raise ValueError("The segmentation contains non-binary labels.")
            m = seg.astype(bool)
            yy = np.flatnonzero(m.any(axis=1))
            if yy.size:
                xx = np.flatnonzero(m.any(axis=0))
                box = np.s_[
                    max(0, yy[0] - 2) : yy[-1] + 3, max(0, xx[0] - 2) : xx[-1] + 3
                ]
                revised, active = smooth_blend(
                    center[j][box], pred[j][box], m[box], (sy, sx), gain
                )
                if not np.isfinite(revised).all():
                    raise FloatingPointError("Non-finite HU after local correction.")
                pred[j][box] = revised
                active_voxels += int(active.sum())
        planes[start : start + len(zs)] = pred
        checks.extend(
            hashlib.sha256(np.ascontiguousarray(im, dtype="<f4").tobytes()).digest()
            for im in pred
        )
        if start == 0 or (start // BATCH) % 50 == 0:
            print(f"  Synthesized {start+len(zs)}/{ct.depth} slices", flush=True)
    raw.flush()
    hdr = native.header.copy()
    hdr.set_data_dtype(np.float32)
    hdr["cal_min"], hdr["cal_max"] = 0.0, 0.0
    out_img = type(native)(raw, native.affine.copy(), header=hdr)
    for form in ("qform", "sform"):
        code = int(native.header[form + "_code"])
        getattr(out_img, "set_" + form)(getattr(native, "get_" + form)(), code=code)
    out_img.header.set_slope_inter(1.0, 0.0)
    nib.save(out_img, str(saved))
    del out_img, planes, raw
    gc.collect()
    (tmp / CFG.TEMP_RAW).unlink()
    check = nib.load(str(saved), keep_file_open=False)
    same_native(native, check)
    return checks, invalid, active_voxels


def plane_digest(image):
    return hashlib.sha256(np.ascontiguousarray(image, dtype="<f4").tobytes()).digest()


def fit_probe(x, y, history=None):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if not np.isfinite(x).all() or set(y) != {0.0, 1.0}:
        raise ValueError("Fitting requires finite features and both binary labels.")
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < CFG.STD_FLOOR] = 1.0
    w = (x - center) / scale
    # Perform eigendecomposition in sample space and project back into feature space.
    values, u = np.linalg.eigh(w @ w.T)
    order = np.flatnonzero(values > max(CFG.PCA_ABS_TOL, values[-1] * CFG.PCA_REL_TOL))[
        ::-1
    ][:PCS]
    singular = np.sqrt(values[order])
    components = (u[:, order].T @ w) / singular[:, None]
    pc_scale = singular / np.sqrt(len(y))
    pcs = (w @ components.T) / pc_scale

    def objective(theta):
        scores = pcs @ theta[:-1] + theta[-1]
        error = expit(scores) - y
        penalty = 0.5 * RIDGE * np.dot(theta[:-1], theta[:-1])
        loss = np.mean(np.logaddexp(0.0, scores) - y * scores) + penalty
        grad = np.r_[pcs.T @ error / len(y) + RIDGE * theta[:-1], error.mean()]
        return loss, grad

    def record(theta):
        if history is not None:
            history.append(float(objective(theta)[0]))

    record(np.zeros(len(order) + 1))
    fit = minimize(
        objective,
        np.zeros(len(order) + 1),
        method="L-BFGS-B",
        jac=True,
        callback=record,
        options={
            "maxiter": CFG.OPT_MAXITER,
            "ftol": CFG.OPT_FTOL,
            "gtol": CFG.OPT_GTOL,
        },
    )
    if not fit.success:
        raise RuntimeError(f"Logistic regression failed: {fit.message}")
    return dict(
        center=center,
        scale=scale,
        components=components,
        pc_scale=pc_scale,
        coef=fit.x[:-1],
        intercept=fit.x[-1],
    )


def roi_medians(x):
    keep = np.isfinite(x).any(axis=0)
    med = np.zeros(x.shape[1], dtype=float)
    if keep.any():
        med[keep] = np.nanmedian(x[:, keep], axis=0)
    return med, keep


def fit_view(a, window, hw, rect):
    lo, hi = window
    a = np.clip((np.where(np.isfinite(a), a, lo) - lo) / (hi - lo), 0, 1)
    t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[:, None]
    small = F.interpolate(
        t, size=hw, mode="bilinear", align_corners=False, antialias=True
    )[:, 0].numpy()
    yy, xx = rect
    out = np.zeros((len(a), SIDE, SIDE), np.float16)
    out[:, yy : yy + hw[0], xx : xx + hw[1]] = small
    return out
