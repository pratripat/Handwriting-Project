"""
Download IAM line images from Hugging Face (Teklia/IAM-line) and write:

    <out>/
        lines/
            train/
            val/
            test/
        manifest_lines.tsv

manifest_lines.tsv columns:
    path, text, writer, split

NOTE:
The Hugging Face version of IAM-line does not provide writer IDs,
so writer="unknown".

This is fine for handwriting recognition, but NOT sufficient for
training a writer/style encoder or handwriting generator that requires
real writer identities.

Usage:

    python prepare_iam_hf.py

or:

    python prepare_iam_hf.py --out ./data/iam

Install:

    pip install datasets pillow
"""

import argparse
import csv
from pathlib import Path

from datasets import load_dataset


# Hugging Face split -> our split name
SPLITS = {
    "train": "train",
    "validation": "val",
    "test": "test",
}


def export(dataset_dict, out_dir):
    out_dir = Path(out_dir)

    # Create output directories
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest_lines.tsv"

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f, delimiter="\t")

        # Header
        writer.writerow([
            "path",
            "text",
            "writer",
            "split"
        ])

        for hf_split, our_split in SPLITS.items():

            if hf_split not in dataset_dict:
                print(f"Skipping missing split: {hf_split}")
                continue

            dataset = dataset_dict[hf_split]

            split_dir = out_dir / "lines" / our_split
            split_dir.mkdir(parents=True, exist_ok=True)

            print(
                f"\nExporting {our_split}: "
                f"{len(dataset)} lines"
            )

            for i, example in enumerate(dataset):

                # Image from Hugging Face
                image = example["image"].convert("L")

                # Output path
                filename = f"{i:05d}.png"

                image_path = split_dir / filename

                # Save image
                image.save(image_path)

                # Store relative path in manifest
                relative_path = image_path.relative_to(out_dir)

                writer.writerow([
                    str(relative_path),
                    example["text"],
                    "unknown",
                    our_split
                ])

                # Progress
                if (i + 1) % 500 == 0:
                    print(
                        f"  {i + 1}/{len(dataset)}"
                    )

    print("\nDone!")
    print(f"Dataset:  {out_dir.resolve()}")
    print(f"Manifest: {manifest_path.resolve()}")


def main():

    parser = argparse.ArgumentParser(
        description="Prepare IAM-line Hugging Face dataset locally."
    )

    parser.add_argument(
        "--out",
        type=str,
        default="./data/iam",
        help="Output directory (default: ./data/iam)"
    )

    parser.add_argument(
        "--repo",
        type=str,
        default="Teklia/IAM-line",
        help="Hugging Face dataset repository"
    )

    args = parser.parse_args()

    print(f"Loading dataset: {args.repo}")
    print("Hugging Face will cache the dataset locally.\n")

    dataset = load_dataset(args.repo)

    export(
        dataset,
        args.out
    )


if __name__ == "__main__":
    main()