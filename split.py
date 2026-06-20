from pathlib import Path
import random
import sys

random.seed(42)

ROOT = Path("data_clean")     # where your cleaned class folders are
SPLITS = Path("splits")
SPLITS.mkdir(exist_ok=True)

VAL_RATIO  = 0.15
TEST_RATIO = 0.15
MIN_VAL = 5
MIN_TEST = 5

def write_lines(path: Path, lines):
    # Force UTF-8 when writing on Windows (prevents cp1252 errors)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")

def main():
    classes = sorted([p.name for p in ROOT.iterdir() if p.is_dir()])
    if not classes:
        print("No classes found in data_clean/. Did you run convert_images.py?", file=sys.stderr)
        return

    # Optional: print classes to confirm any non-ASCII names
    print("Found classes:", classes)

    train, val, test = [], [], []
    for c in classes:
        imgs = sorted((ROOT / c).glob("*.png"))
        if not imgs:
            print(f"WARNING: no images in {c}", file=sys.stderr)
            continue
        random.shuffle(imgs)
        n = len(imgs)
        n_test = max(MIN_TEST, int(TEST_RATIO * n))
        n_val  = max(MIN_VAL,  int(VAL_RATIO * n))
        test.extend([f"{c}|{p}" for p in imgs[:n_test]])
        val.extend([f"{c}|{p}"  for p in imgs[n_test:n_test+n_val]])
        train.extend([f"{c}|{p}" for p in imgs[n_test+n_val:]])

    write_lines(SPLITS / "train.txt", train)
    write_lines(SPLITS / "val.txt",   val)
    write_lines(SPLITS / "test.txt",  test)

    print(f"Made splits → {SPLITS}/train.txt, val.txt, test.txt")
    print(f"Train: {len(train)}  Val: {len(val)}  Test: {len(test)}  Classes: {len(classes)}")

if __name__ == "__main__":
    main()