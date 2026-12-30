"""Choose the 14-class CPU pilot using only four real validation trays."""
import argparse
import csv
from pathlib import Path

from prepare import OUT, dump

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['augmentation','resolution'])
    phase=parser.parse_args().phase
    with (OUT/'comparison.csv').open(encoding='utf-8-sig',newline='') as handle:
        rows=[row for row in csv.DictReader(handle)
              if row['subset']=='tray_validation' and row['scope']=='operating14' and '_e5' in row['model']]
    if phase=='augmentation':
        rows=[r for r in rows if int(r['size'])==416]
        assert len(rows)==5,len(rows)
    else:
        import json
        winner=json.loads((OUT/'validation_augmentation.json').read_text(encoding='utf8'))['selected']['model']
        rows=[r for r in rows if r['model']==winner]
        assert {int(r['size']) for r in rows}=={320,416,640}
    def rank(row):
        return (int(row['correct']),-int(row['count_error']),-int(row['false_positive']),
                float(row['mAP50']),-float(row['cpu_p50_ms']))
    ordered=sorted(rows,key=rank,reverse=True)
    dump(OUT/f'validation_{phase}.json',dict(criterion='correct class and location, count error, false positives, mAP50, CPU median',
                                            selected=ordered[0],rows=ordered))
    print(ordered[0]['model'])
if __name__=='__main__':
    main()

