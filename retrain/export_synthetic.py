"""Collect the A->B translations of a CycleGAN test run into the pad_train synthetic-source layout.

    python export_synthetic.py --results pytorch-CycleGAN-and-pix2pix/results/plus_fsc/test_latest/images
                               --data-root <data root> --name CycleGAN-fsc --dataset PLUS

Writes <data-root>/<name>/<synthetic_dir>/spoof/samples/sample_<i>.png (grayscale), where synthetic_dir is
PLUS_matched, IDIAP or SCUT as in pad_train's config. Evaluate afterwards with
    python ../tools/run_pad_train_cleaned.py --data-root <data-root> --source <name> --datasets <dataset> --out ...
"""
import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

SYN_DIR = {"PLUS": "PLUS_matched", "IDIAP": "IDIAP", "SCUT": "SCUT"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="CycleGAN results/<name>/test_latest/images folder")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--name", required=True, help="synthetic source name, e.g. CycleGAN-fsc")
    ap.add_argument("--dataset", default="PLUS", choices=list(SYN_DIR))
    ap.add_argument("--ref-dir", default=None, help="optional folder of original testA images to crop padded outputs back to native (W, H)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="CPU worker threads for image conversion")
    a = ap.parse_args()

    src = sorted(Path(a.results).glob("*_fake.png")) or sorted(Path(a.results).glob("*_fake_B.png"))   # "test" model writes *_fake.png
    if not src:
        raise SystemExit(f"no *_fake.png or *_fake_B.png in {a.results}")

    target_size = None
    if a.ref_dir:
        ref_files = sorted(p for p in Path(a.ref_dir).iterdir() if p.is_file() and p.suffix.lower() in (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"))
        if ref_files:
            with Image.open(ref_files[0]) as ref_img:
                target_size = ref_img.size

    dst = Path(a.data_root) / a.name / SYN_DIR[a.dataset] / "spoof" / "samples"
    dst.mkdir(parents=True, exist_ok=True)

    def _save_one(item: tuple[int, Path]) -> None:
        i, f = item
        with Image.open(f) as img:
            out = img.convert("L")
            if target_size is not None and (out.width > target_size[0] or out.height > target_size[1]):
                out = out.crop((0, 0, target_size[0], target_size[1]))
            out.save(dst / f"sample_{i}.png")

    workers = max(1, a.workers)
    if workers == 1:
        for item in enumerate(src):
            _save_one(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_save_one, enumerate(src)))
    print(f"{len(src)} synthetic PAI -> {dst} ({workers} workers)")


if __name__ == "__main__":
    main()
