"""Build an offline viewer. Photos stay in their existing local folders."""
import argparse
import csv
import json
import os
from pathlib import Path

from evaluate import HERE, ROOT, read, references, replay, sources, summarize

TITLES = {
    "29596492": "에그타르트 3개", "177801810": "시나몬롤 8개", "0f78162c042bb8c5": "프레첼 8개",
    "tray_e7a8a434fe7f4ba9": "여러 종류의 빵 8개", "tray_eb4a027260e0462c": "크루아상과 머핀 9개",
    "tray_01bbcbd7d07643b8": "소금빵 2개", "6071095": "초코머핀 4개", "7418f4ba97714332": "프레첼 2개",
    "2513894": "에그타르트 22개", "10302225": "시나몬롤 3개",
    "empty_0": "합성 빈 트레이 A", "empty_1": "합성 빈 트레이 B",
}


def render(folder):
    results = replay(folder)
    refs, photos = references(), sources()
    catalog = {r["id"]:r for r in read(ROOT / "data/bread20_intake_20261130/intake_manifest.json")}
    with (ROOT/"products.csv").open(encoding="utf-8-sig") as f:
        names = {r["class_id"]:r["name"] for r in csv.DictReader(line for line in f if line.strip())}
    examples = []
    for key, title in TITLES.items():
        row, = [r for r in results if r["id"] == key]
        info = read(folder / f"{key}.json")
        path = Path(os.path.relpath(ROOT/photos[key]["path"], folder)).as_posix()
        credit = {k:catalog[key][k] for k in ("author","license","source_url","license_url")} if key in catalog else None
        examples.append(dict(**row, title=title, image=path, credit=credit, boxes=info["rows"],
                             size=info["size"], labels=refs.get(key, {}).get("truth", [])))
    data = dict(names=names, examples=examples, summary=summarize(results))
    template = (HERE/"view.html").read_text(encoding="utf8")
    with (folder/"index.html").open("x", encoding="utf8") as f:
        f.write(template.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    render(parser.parse_args().folder.resolve())
