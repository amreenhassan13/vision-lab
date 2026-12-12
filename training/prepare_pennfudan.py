"""Prepare a Penn-Fudan pedestrian split in YOLO detection format."""
import argparse
import hashlib
import io
import json
import random
import re
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
BOX = re.compile(r'Bounding box for object\s+\d+.*?:\s*\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)')
COUNT = re.compile(r'Objects with ground truth\s*:\s*(\d+)')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True, help="Path to PennFudanPed.zip; downloaded if absent")
    parser.add_argument("--out", type=Path, required=True, help="New output directory for YOLO dataset")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, args.archive)
    root = args.out.resolve()
    if root.exists() and any(root.iterdir()):
        raise SystemExit("Output directory is not empty; choose a new directory.")
    root.mkdir(parents=True, exist_ok=True)
    counts = {}
    with zipfile.ZipFile(args.archive) as z:
        images = sorted(n for n in z.namelist() if n.startswith("PennFudanPed/PNGImages/") and n.endswith(".png"))
        penn = [n for n in images if Path(n).name.startswith("PennPed")]
        fudan = [n for n in images if Path(n).name.startswith("FudanPed")]
        if len(images) != 170 or len(penn) != 96 or len(fudan) != 74:
            raise ValueError(f"Unexpected dataset counts: {len(images)}, {len(penn)}, {len(fudan)}")
        random.Random(args.seed).shuffle(penn)
        groups = {"train": penn[:80], "val": penn[80:], "test": fudan}
        manifest = {}
        for split, items in groups.items():
            image_dir, label_dir = root / "images" / split, root / "labels" / split
            image_dir.mkdir(parents=True); label_dir.mkdir(parents=True)
            objects = 0
            for name in items:
                filename = Path(name).name
                stem = Path(filename).stem
                raw_image = z.read(name)
                with Image.open(io.BytesIO(raw_image)) as im:
                    width, height = im.size
                annotation = z.read(f"PennFudanPed/Annotation/{stem}.txt").decode("utf-8")
                boxes = BOX.findall(annotation)
                match = COUNT.search(annotation)
                if not match or len(boxes) != int(match.group(1)):
                    raise ValueError(f"Annotation count mismatch for {stem}: {len(boxes)}")
                labels = []
                for box in boxes:
                    xmin, ymin, xmax, ymax = map(int, box)
                    x1, y1, x2, y2 = xmin - 1, ymin - 1, xmax, ymax
                    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                        raise ValueError(f"Invalid bounding box for {stem}: {box}")
                    labels.append(f"0 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
                (image_dir / filename).write_bytes(raw_image)
                (label_dir / f"{stem}.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")
                objects += len(labels)
            counts[split] = {"images": len(items), "objects": objects}
            manifest[split] = [Path(x).name for x in items]
    yaml_path = root / "dataset.yaml"
    yaml_path.write_text("path: '" + root.as_posix().replace("'", "''") + "'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n", encoding="utf-8")
    record = {"source": URL, "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(), "split_seed": args.seed, "counts": counts, "files": manifest}
    (root / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({"dataset_yaml": str(yaml_path), "counts": counts}, indent=2), flush=True)

if __name__ == "__main__":
    main()
