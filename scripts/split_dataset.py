import argparse
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Split raw DHF-DTI dataset text files.")
    parser.add_argument("--input", required=True, help="Raw input text file.")
    parser.add_argument("--output-dir", required=True, help="Directory for train.txt and test.txt.")
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Test split ratio. The default 0.2 uses an 80/20 train/test split.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    return parser.parse_args()


def read_lines(input_file):
    return [line for line in Path(input_file).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_lines(output_dir, train_lines, test_lines):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (output_dir / "test.txt").write_text("\n".join(test_lines) + "\n", encoding="utf-8")


def random_split(lines, test_ratio, seed):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(lines))
    test_size = int(round(len(lines) * test_ratio))
    test_indices = set(indices[:test_size])
    train_lines = [line for index, line in enumerate(lines) if index not in test_indices]
    test_lines = [line for index, line in enumerate(lines) if index in test_indices]
    return train_lines, test_lines


def main():
    args = parse_args()
    lines = read_lines(args.input)
    train_lines, test_lines = random_split(lines, args.test_ratio, args.seed)
    write_lines(args.output_dir, train_lines, test_lines)
    print(f"Train samples: {len(train_lines)}")
    print(f"Test samples: {len(test_lines)}")


if __name__ == "__main__":
    main()
