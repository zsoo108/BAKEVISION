import concurrent.futures
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageOps

project = Path.cwd()
experiment = Path(__file__).resolve().parent
roots = [project / s for s in ('data','artifacts','test_images','experiments')]
roots += [project.parent / 'BAKEVISION_synthetic_trays_200/images']
suffixes = {'.jpg','.jpeg','.png','.webp','.bmp'}

def fingerprint(path):
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert('L')
        hashes = []
        for variant in (gray, ImageOps.mirror(gray)):
            small = variant.resize((9, 8), Image.Resampling.LANCZOS)
            pixels = list(small.get_flattened_data() if hasattr(small, 'get_flattened_data') else small.getdata())
            bits = (pixels[y*9+x] > pixels[y*9+x+1] for y in range(8) for x in range(8))
            hashes.append(sum(bit << k for k,bit in enumerate(bits)))
    return hashlib.sha256(path.read_bytes()).hexdigest(), hashes

def indexed(path):
    relative = path.relative_to(project.parent).as_posix()
    try:
        sha, hashes = fingerprint(path)
    except (OSError, ValueError) as error:
        return relative, None, str(error)
    return relative, sha, hashes

def main():
    paths = []
    for root in roots:
        assert root.is_dir(), root
        for folder, dirs, files in os.walk(root):
            dirs[:] = [name for name in dirs if Path(folder) / name != experiment]
            paths.extend(Path(folder)/name for name in files if Path(name).suffix.lower() in suffixes)
    rows = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for count, row in enumerate(pool.map(indexed, paths), 1):
            rows.append(row)
            if count % 2000 == 0:
                print('indexed', count, flush=True)
    data = {'roots': [p.relative_to(project.parent).as_posix() for p in roots], 'rows':rows}
    (experiment/'hold_recheck/fingerprint_index.json').write_text(json.dumps(data), encoding='utf-8')
    print('complete',len(rows), flush=True)

if __name__ == '__main__':
    main()

