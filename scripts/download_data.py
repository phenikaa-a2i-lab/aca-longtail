"""Download official MedMNIST+ datasets (28x28 and 224x224) for reproducible training."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real MedMNIST+ archives (28x28 and 224x224).")
    parser.add_argument("--data-root", type=Path, default=Path("./data/medmnist"))
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["dermamnist", "pneumoniamnist", "breastmnist"],
        choices=["dermamnist", "pneumoniamnist", "breastmnist"],
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[28, 224], choices=[28, 224])
    args = parser.parse_args()

    import medmnist
    from medmnist import INFO

    args.data_root.mkdir(parents=True, exist_ok=True)
    for ds_flag in args.datasets:
        cls_name = INFO[ds_flag]["python_class"]
        ds_cls = getattr(medmnist, cls_name)
        for sz in args.sizes:
            print(f"Downloading {ds_flag} (size={sz}) -> {args.data_root} ...", flush=True)
            ds_cls(split="train", root=str(args.data_root), size=sz, download=True)
    print("All requested MedMNIST+ datasets are ready.")


if __name__ == "__main__":
    main()
