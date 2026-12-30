"""Extract frozen CLIP features on CPU with an atomic per-source cache."""
import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CLIP = ROOT / 'models/dino-clip/clip'


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def box_pixels(box, width, height):
    x, y, w, h = box
    return ((x - w/2)*width, (y - h/2)*height, (x + w/2)*width, (y + h/2)*height)


def baseline():
    records = read(ROOT / 'artifacts/rtdetr_bread_dataset_v1/real_manifest.json')
    rows = []
    groups, sources, fingerprints = {}, {}, {}
    for entry in records:
        path = ROOT / entry['source']
        content_hash = digest(path)
        label = (ROOT / entry['label']).read_text().split()
        assert len(label) == 5 and int(label[0]) == entry['cls']
        assert np.allclose([float(n) for n in label[1:]], entry['box'], rtol=0, atol=1e-7)
        assert content_hash == entry['sha256']
        for seen, key in [(groups, entry['group']), (sources, content_hash), (fingerprints, entry['phash'])]:
            assert seen.setdefault(key, entry['split']) == entry['split']
        rows.append(dict(id=entry['id'], path=path.relative_to(ROOT).as_posix(), sha256=content_hash,
                         bbox=entry['box'], class_id=entry['cls'], split=entry['split'], group=entry['group'],
                         kind='single_bread_v4', license=entry['license'], source_url=entry['source_url']))
    return rows


class Encoder:
    def __init__(self, threads):
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        sys.path.insert(0, str(ROOT))
        import torch
        from transformers import CLIPModel, CLIPProcessor
        from backend.services.dino_clip import clip_class_vectors, photo_clip_configuration

        torch.set_num_threads(threads)
        self.torch = torch
        self.processor = CLIPProcessor.from_pretrained(CLIP, local_files_only=True)
        self.model = CLIPModel.from_pretrained(CLIP, local_files_only=True, use_safetensors=False,
                                               weights_only=True).eval().requires_grad_(False)
        self.model.to('cpu')
        groups, ids = photo_clip_configuration()
        names = sorted(groups, key=ids.get)
        tokens = self.processor(text=[text for name in names for text in groups[name]], padding=True, return_tensors='pt')
        with torch.inference_mode():
            vectors = clip_class_vectors(self.model.get_text_features(**tokens), [len(groups[name]) for name in names])
        self.text = vectors.cpu().numpy()

    def images(self, images):
        inputs = self.processor(images=images, return_tensors='pt')
        with self.torch.inference_mode():
            vectors = self.model.get_image_features(**inputs)
            return self.torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()


def crop(row):
    with Image.open(ROOT / row['path']) as source:
        im = ImageOps.exif_transpose(source).convert('RGB')
    return im.crop(box_pixels(row['bbox'], *im.size)) if row.get('bbox') else im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extras', type=Path)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    rows = baseline() + (read(args.extras) if args.extras else [])
    assert len({row['id'] for row in rows}) == len(rows)
    for row in rows:
        assert digest(ROOT / row['path']) == row['sha256']
    # Include model and crop policy in the partition key to prevent stale embeddings.
    signature = hashlib.sha256(('clip-v1:' + digest(CLIP / 'pytorch_model.bin') +
                               digest(CLIP / 'preprocessor_config.json')).encode()).hexdigest()
    cache = OUT / 'cache' / signature
    cache.mkdir(parents=True, exist_ok=True)
    keys = [cache / (hashlib.sha256(json.dumps([row['sha256'], row.get('bbox')]).encode()).hexdigest() + '.npy')
            for row in rows]
    pending = [index for index, key in enumerate(keys) if not key.is_file()]
    started = time.perf_counter()
    print(f'{len(rows)} rows; {len(pending)} uncached; CPU threads={args.threads}', flush=True)
    encoder = Encoder(args.threads)
    total_batch_seconds = 0.0
    for start in range(0, len(pending), args.batch):
        indices = pending[start:start + args.batch]
        t0 = time.perf_counter()
        embeddings = encoder.images([crop(rows[index]) for index in indices])
        total_batch_seconds += time.perf_counter()-t0
        for index, vector in zip(indices, embeddings, strict=True):
            temporary = keys[index].with_suffix('.part')
            with temporary.open('wb') as file:
                np.save(file, vector, allow_pickle=False)
            temporary.replace(keys[index])
        if start % (args.batch * 12) == 0:
            print(f'{start+len(indices)}/{len(pending)} embedded', flush=True)
    arrays = np.stack([np.load(key, allow_pickle=False) for key in keys])
    with (OUT / 'embeddings.part').open('wb') as file:
        np.savez_compressed(file, X=arrays, clip_text=encoder.text, id=np.array([row['id'] for row in rows]),
                            y=np.array([row['class_id'] for row in rows]), split=np.array([row['split'] for row in rows]))
    (OUT / 'embeddings.part').replace(OUT / 'embeddings.npz')
    save(OUT / 'dataset.json', rows)
    save(OUT / ('extraction_with_extras.json' if args.extras else 'extraction_baseline.json'),
         dict(shape=list(arrays.shape), uncached=len(pending), reused=len(rows)-len(pending),
              clip_batch_seconds=total_batch_seconds, elapsed_seconds=time.perf_counter()-started,
              threads=args.threads,batch=args.batch, counts=[list(item) for item in Counter(
                  (r['split'], r['class_id']) for r in rows).items()]))


if __name__ == '__main__':
    main()
