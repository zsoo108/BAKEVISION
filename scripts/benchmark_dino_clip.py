"""Run one local photo through the same service used by FastAPI."""
import argparse
import base64
import hashlib
import io
import json
import platform
import sqlite3
from collections import Counter
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageDraw

from backend.database.store import DomainError
from backend.services.dino_clip import CLASS_ALIASES, CONFIG, DinoClip


def summarize(detections, class_key):
    classes = (row[class_key] for row in detections)
    return dict(sorted(Counter(CLASS_ALIASES.get(name, name) for name in classes).items()))


def comparison(path, reference_image, image_sha256, detections):
    ref = json.loads(path.read_text(encoding='utf-8-sig'))
    ref_hash = hashlib.sha256(reference_image.read_bytes()).hexdigest()
    if ref_hash != image_sha256:
        raise ValueError('The reference image and benchmark input are not byte-identical.')
    # Raw predictions and user corrections are kept separate.
    original = ref['items']
    counts = summarize(original, 'predicted_class')
    return dict(
        reference_json=str(path), reference_image_sha256=ref_hash,
        local_raw_counts=summarize(detections, 'predicted_class'),
        colab_raw_counts=counts,
        colab_user_confirmed_counts=summarize(
            [row for row in original if row.get('confirmed_class')], 'confirmed_class',
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='A new results directory.')
    parser.add_argument('--db', type=Path, default=Path('backend/storage/bakery.sqlite3'))
    parser.add_argument('--colab-json', type=Path)
    parser.add_argument('--colab-image', type=Path)
    parser.add_argument('--repeat', type=int, default=1, help='Number of additional runs using the loaded models.')
    args = parser.parse_args()
    if bool(args.colab_json) != bool(args.colab_image):
        parser.error('Pass both --colab-json and --colab-image to compare results.')
    if args.output.exists():
        parser.error('Choose a new output directory.')
    if args.repeat < 0:
        parser.error('--repeat must be nonnegative.')
    if args.image.stat().st_size > 10 * 1024 * 1024:
        parser.error('Image exceeds 10 MiB.')
    content = args.image.read_bytes()
    image_sha256 = hashlib.sha256(content).hexdigest()
    try:
        with closing(sqlite3.connect(args.db.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            products = [dict(row) for row in db.execute('SELECT id,class_id,name,price FROM products')]
        baseline = comparison(args.colab_json, args.colab_image, image_sha256, []) if args.colab_json else None
        engine = DinoClip()
        result = engine.analyze(content, products)
        result['repeat_metrics'] = [engine.analyze(content, products)['metrics'] for _ in range(args.repeat)]
    except (DomainError, ValueError, KeyError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f'{exc}\n')
    if baseline is not None:
        baseline['local_raw_counts'] = summarize(result['detections'], 'predicted_class')
    result['reference_comparison'] = baseline
    result['input_sha256'] = image_sha256
    result['config'] = CONFIG
    result['versions'] = {pkg: version(pkg) for pkg in ('torch', 'torchvision', 'transformers', 'Pillow', 'psutil')}
    result['versions']['python'] = platform.python_version()
    encoded = result.pop('image').split(',', 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as source:
        marked = source.convert('RGB')
    draw = ImageDraw.Draw(marked)
    for detection in result['detections']:
        box = detection['box']
        color = '#ffcc33' if detection['needs_review'] else '#25df9a'
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0] + 2, box[1] + 2), f"#{detection['detection_id']} {detection['predicted_class']}",
                  fill=color, stroke_width=1, stroke_fill='black')
    args.output.mkdir(parents=True, exist_ok=False)
    marked.save(args.output / 'annotated.png')
    (args.output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result['metrics'], indent=2))
    print(args.output.resolve())


if __name__ == '__main__':
    main()
