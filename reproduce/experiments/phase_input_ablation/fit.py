"""Explicit single-arm S10 refit for holders of the verified, prepared inputs."""

import argparse
from pathlib import Path

from chronoregnet.circagrn.module_b import fit
from prepare import HASHES, PROTOCOL, verify, verify_unit


def run(prepared, skeleton, output, ct, arm):
    unit = prepared / ct
    verify(skeleton, HASHES["skeleton"])
    verify_unit(unit, ct)
    destination = output / ct / arm
    if destination.exists():
        raise FileExistsError(f"Use a fresh fit directory: {destination}")
    return fit(unit / f"{arm}_phase.npy", skeleton, unit / "module_a", destination,
               phase_kappa_path=unit / "phase_kappa.npy", source_mask_path=unit / "source_mask.npy",
               seed=PROTOCOL["effective_CT_seeds"][ct], resume=False, **PROTOCOL["fit"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--skeleton", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ct", choices=PROTOCOL["ct_order"], required=True)
    parser.add_argument("--arm", choices=PROTOCOL["arms"], required=True)
    args = parser.parse_args()
    run(**vars(args))
