"""Paired case discovery, grid checks, aortic segmentation and atomic file writes."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import re
import subprocess
import uuid

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from config import Config as C
from algorithms import AxialVolume, corner_gap, plain_nii, sha


def device():
    return torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if C.DEVICE == "auto"
        else C.DEVICE
    )


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, default=str, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def file_stamp(path):
    path = Path(path)
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


@contextmanager
def atomic(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{uuid.uuid4().hex}.{path.name}")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, obj):
    with atomic(path) as tmp:
        tmp.write_text(
            json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )


def save_csv(path, rows):
    with atomic(path) as tmp:
        pd.DataFrame(rows).to_csv(tmp, index=False, encoding="utf-8-sig")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def case_id(path, known=()):
    stem = re.sub(r"\.nii(?:\.gz)?$", "", Path(path).name, flags=re.I)
    if stem not in known:
        stem = re.sub(r"_(?:plain|enhance)(?:_0000)?$|_0000$", "", stem, flags=re.I)
    if not stem or stem in {".", ".."} or Path(stem).name != stem:
        raise ValueError(f"Invalid case identifier: {path}")
    return stem


def scan(folder, known=()):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name.lower().endswith((".nii", ".nii.gz")):
            key = case_id(path, known)
            if key in result:
                raise ValueError(f"Duplicate case {key} in {folder}")
            result[key] = path
    if not result or len({s.casefold() for s in result}) != len(result):
        raise ValueError(
            f"Empty input directory or duplicate case identifiers in {folder}"
        )
    return result


def prepare_cases():
    cols = ["id", "patient_group", "split", "label"]
    try:
        df = pd.read_csv(
            C.LABELS,
            dtype=str,
            usecols=cols,
            encoding="utf-8-sig",
            keep_default_na=False,
        )
    except UnicodeDecodeError:
        df = pd.read_csv(
            C.LABELS, dtype=str, usecols=cols, encoding="gb18030", keep_default_na=False
        )
    df = df.apply(lambda s: s.str.strip())
    if df.groupby("patient_group").split.nunique().gt(1).any():
        raise ValueError("A patient appears in multiple data splits.")
    df = df.loc[df.split.isin(["train", "val"]), cols].copy()
    if (
        df.id.duplicated().any()
        or df.eq("").any().any()
        or not df.label.isin(["0", "1"]).all()
    ):
        raise ValueError("Invalid case IDs, patient groups or binary labels.")
    rows = []
    for split in ("train", "val"):
        group = df[df.split == split]
        known = set(group.id)
        ct, cta = [
            scan(C.DATA / split / m, known) for m in (C.PLAIN_FOLDER, C.CTA_FOLDER)
        ]
        if set(ct) != known or set(cta) != known:
            raise ValueError(f"{split} images and labels must have matching IDs.")
        for r in group.sort_values("id").itertuples(index=False):
            v, a = AxialVolume(ct[r.id]), AxialVolume(cta[r.id])
            gap = corner_gap(v, a)
            rows.append(
                dict(
                    case_id=r.id,
                    patient_group=r.patient_group,
                    split=split,
                    label=int(r.label),
                    plain_path=str(ct[r.id].relative_to(C.DATA)),
                    cta_path=str(cta[r.id].relative_to(C.DATA)),
                    depth=int(v.depth),
                    grid_gap_mm=gap,
                )
            )
    save_csv(C.CASES, rows)
    return cases()


def cases():
    frame = pd.read_csv(C.CASES, dtype={"case_id": str, "patient_group": str})
    for col in ("plain_path", "cta_path"):
        frame[col] = frame[col].map(lambda p: C.DATA / p)
    return frame


@contextmanager
def unpack_volumes(*sources):
    temp = C.TEMP
    temp.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=temp) as name:
        folder = Path(name)
        yield [plain_nii(p, folder, f"v{i}") for i, p in enumerate(sources)]


def mask_path(split, cid):
    return C.MASKS / split / cid / C.MASK_NAME


def seg_config():
    env = os.environ.copy()
    exe = Path(C.SEG_PYTHON).resolve(strict=True)
    root = exe.parent.parent if exe.parent.name.lower() == "scripts" else exe.parent
    env.update(
        PYTHONIOENCODING="utf-8",
        PYTHONUTF8="1",
        TOTALSEG_WEIGHTS_PATH=str(C.SEG_WEIGHTS),
        TOTALSEG_HOME_DIR=str(C.SEG_HOME),
        nnUNet_n_proc_DA="1",
    )
    env["PATH"] = os.pathsep.join(
        [
            str(exe.parent),
            str(root / "Scripts"),
            str(root / "Library" / "bin"),
            env.get("PATH", ""),
        ]
    )
    weights = []
    for code in (f"Dataset{i}" for i in C.SEG_IDS):
        files = list(C.SEG_WEIGHTS.glob(code + "*/**/fold_0/checkpoint_final.pth"))
        if not files:
            raise FileNotFoundError(
                f"Missing {code} under {C.SEG_WEIGHTS}. Run setup_environment.py first."
            )
        for weight in sorted(files):
            weights.extend(
                file_stamp(p)
                for p in (
                    weight,
                    weight.parent.parent / "plans.json",
                    weight.parent.parent / "dataset.json",
                )
            )
    probe = subprocess.run(
        [
            str(exe),
            "-c",
            "import torch,json;from importlib.metadata import version;print(json.dumps([version('TotalSegmentator'),str(torch.__version__),torch.cuda.is_available()]))",
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    version, backend, gpu = json.loads(probe.stdout.strip().splitlines()[-1])
    if version != C.SEG_VERSION:
        raise ValueError(f"Expected TotalSegmentator {C.SEG_VERSION}; found {version}.")
    dev = ("gpu" if gpu else "cpu") if C.SEG_DEVICE == "auto" else C.SEG_DEVICE
    io_mode = "standard"
    if os.name == "nt":
        test = subprocess.run(
            [
                str(exe),
                "-c",
                "from multiprocessing import Manager\nwith Manager() as m:\n    m.Event().set()",
            ],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if test.returncode:
            if "WaitNamedPipe" not in test.stderr and "PipeClient" not in test.stderr:
                raise RuntimeError(test.stderr[-1600:])
            io_mode = "sequential"
    env["METHOD1_SEG_IO"] = io_mode
    runner = C.SEG_RUNNER
    return (
        exe,
        env,
        dev,
        fingerprint(
            [
                weights,
                version,
                backend,
                dev,
                io_mode,
                C.SEG_TASK,
                C.SEG_ROI,
                sha(runner),
            ]
        ),
    )


def ensure_mask(split, cid, plain, setup, destination=None):
    dest = mask_path(split, cid) if destination is None else Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    exe, env, dev, identity = setup
    sig = fingerprint([file_stamp(plain), identity])
    meta = dest.with_name(C.MASK_INFO)
    with FileLock(str(dest) + ".lock"):
        if dest.is_file() and meta.is_file():
            info = read_json(meta)
            if info["source"] == sig and info["sha256"] == sha(dest):
                return dest
        with TemporaryDirectory(dir=dest.parent) as name:
            args = [
                str(exe),
                str(C.SEG_RUNNER),
                "-i",
                str(plain),
                "-o",
                name,
                "--task",
                C.SEG_TASK,
                "--roi_subset",
                C.SEG_ROI,
                "--device",
                dev,
                "--nr_thr_saving",
                str(C.SEG_SAVE_WORKERS),
            ]
            log = dest.with_name(C.SEG_LOG)
            with log.open("w", encoding="utf-8") as output:
                result = subprocess.run(
                    args, stdout=output, stderr=subprocess.STDOUT, env=env
                )
            if result.returncode:
                raise RuntimeError(
                    f"Segmentation failed. See {log}.\n{log.read_text(encoding='utf-8',errors='replace')[-1200:]}"
                )
            made = Path(name) / (C.SEG_ROI + ".nii.gz")
            corner_gap(AxialVolume(plain), AxialVolume(made))
            checksum = sha(made)
            os.replace(made, dest)
            write_json(meta, dict(source=sig, sha256=checksum))
    return dest
