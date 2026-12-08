"""Fit the enhancement gain and the patient-grouped, out-of-fold Method 1 classifier."""

import torch

from config import Config as C
from data_io import prepare_cases, ensure_mask, seg_config
from training import prepare_patches, train_oof, fit_gain, fit_head


def main():
    torch.set_num_threads(min(torch.get_num_threads(), C.TORCH_THREADS))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    frame = prepare_cases()
    setup = seg_config()
    for row in frame.loc[frame.split.eq("train")].itertuples():
        ensure_mask("train", row.case_id, row.plain_path, setup)
    plan = prepare_patches(frame)
    train_oof(frame, plan)
    gain, _ = fit_gain(frame)
    fit_head(frame)
    print(f"Fitted gain: {gain:.6f} HU. Classifier: {C.TRAINED / C.CLASSIFIER}")


if __name__ == "__main__":
    main()
