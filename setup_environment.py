"""Install project dependencies and cache the external TotalSegmentator models once."""

import os
from pathlib import Path
import subprocess
import sys

from config import Config as C


def pip(python, *packages):
    subprocess.run([str(python), "-m", "pip", "install", *packages], check=True)


def setup_torch(python):
    extra = ["--index-url", C.TORCH_INDEX_URL] if C.TORCH_INDEX_URL else []
    pip(python, C.TORCH_SPEC, C.TORCHVISION_SPEC, *extra)


def main():
    current = Path(sys.executable).resolve()
    seg_python = Path(C.SEG_PYTHON).resolve(strict=True)
    setup_torch(current)
    pip(current, "-r", str(C.SETUP_REQUIREMENTS))
    if seg_python != current:
        setup_torch(seg_python)
    pip(
        seg_python,
        f"nnunetv2=={C.NNUNET_VERSION}",
        f"TotalSegmentator=={C.SEG_VERSION}",
    )
    env = dict(
        os.environ,
        TOTALSEG_HOME_DIR=str(C.SEG_HOME),
        TOTALSEG_WEIGHTS_PATH=str(C.SEG_WEIGHTS),
    )
    C.SEG_WEIGHTS.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(seg_python), "-m", C.SEG_MODULE, "--task", C.SEG_TASK], env=env, check=True
    )

    from data_io import seg_config, device
    from infer_one import load_models

    _, _, seg_device, _ = seg_config()
    load_models(device())
    print(
        f"Environment ready. Generator device: {device()}; segmentation device: {seg_device}."
    )


if __name__ == "__main__":
    main()
