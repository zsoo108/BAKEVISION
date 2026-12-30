"""Check split isolation, cache reuse and the frozen validation-to-test sequence."""
from collections import Counter
from common import INTAKE, IDS, OUT, R2, ROOT, digest, read, save, test_scenes, validation_scenes
from data_features import TECHNIQUES, author_group
from detect import key
import numpy as np

def main():
    checks=read(INTAKE/'preservation_hashes.json')
    assert all(digest(ROOT/p)==sha for p,sha in checks.items())
    real=np.load(OUT/'real_features.npz',allow_pickle=False)
    source=np.load(R2/'embeddings.npz',allow_pickle=False)
    enabled=np.isin(source['y'],IDS)
    assert len(source['X'])==1750 and real['reused']==enabled.sum()
    assert np.array_equal(real['X'][:enabled.sum()],source['X'][enabled])
    assert np.array_equal(real['clip_text'],source['clip_text'])
    rows=read(OUT/'object_manifest.json')
    originals={r['id']:r for r in rows}
    assert len(rows)==len(originals)==len(real['X'])
    prior=read(R2/'dataset.json')
    seen={author_group(r):r['split'] for r in prior}
    scenes=validation_scenes()+test_scenes()
    assert len(scenes)==len({s['sha256'] for s in scenes})
    hashes={s['sha256'] for s in scenes}
    source_splits={}
    for r in rows:
        assert r['class_id'] in IDS and r['sha256'] not in hashes
        assert seen.setdefault(author_group(r),r['split'])==r['split']
        assert source_splits.setdefault(r['sha256'],r['split'])==r['split']
    augment=read(OUT/'augmentation_manifest.json')
    assert set(r['technique'] for r in augment)==set(TECHNIQUES)
    assert all(originals[p]['split']=='train' for r in augment for p in r['parents'])
    frozen=OUT/'frozen_validation_plan.json'
    plan=read(frozen)
    tests=[OUT/'detection_test'/(row['id']+'.json') for row in test_scenes()]
    assert all(file.stat().st_mtime>=frozen.stat().st_mtime for file in tests)
    assert all(key(plan['geometry']) in read(f)['runs'] for f in tests)
    metrics=read(OUT/'tray_comparison.json')
    assert len(metrics)==27 and all(m['truth14'] in (20,33,53) for m in metrics)
    fresh=[r for r in rows if r['id'].startswith('new:')]
    report=dict(preserved_files=len(checks),cached_embeddings=int(enabled.sum()),total_real_vectors=len(rows),
        new_real_photos=len({r['sha256'] for r in fresh}),new_object_vectors=len(fresh),
        new_single_photos=len({r['sha256'] for r in fresh if r['kind']=='single'}),
        new_multi_photos=len({r['sha256'] for r in fresh if r['kind']=='multi'}),
        real_objects_by_split=dict(Counter(r['split'] for r in rows)),
        new_objects_by_split=dict(Counter(r['split'] for r in fresh)),
        augmentation=dict(Counter(r['technique'] for r in augment)),
        synthetic_trays=len(list((OUT/'synthetic_trays').glob('*.jpg'))),
        validation_scenes=len(validation_scenes()),test_scenes=len(tests))
    save(OUT/'verification.json',report)
    print('Verified',report,flush=True)

if __name__=='__main__':
    main()
