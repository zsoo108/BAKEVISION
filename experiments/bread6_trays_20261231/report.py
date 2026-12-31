"""Build a local review page with relative links to the unmodified photos."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf8"))


def main():
    manifest = read("dataset/manifest.json")
    photos = [r for r in manifest["records"] if r["split"] in ("test", "challenge")]
    payload = dict(photos=photos, models=read("metrics.json"),
                   names={p["catalog_class_id"]:p["product"] for p in manifest["mapping"]})
    html = (HERE / "review.template.html").read_text(encoding="utf8")
    safe = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    (HERE / "review.html").write_text(html.replace("/*DATA*/", safe), encoding="utf8")


if __name__ == "__main__":
    main()
