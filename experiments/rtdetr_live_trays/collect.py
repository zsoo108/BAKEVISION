"""Capture, import, and manually label independent webcam trays."""

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent / "dataset"
KST = timezone(timedelta(hours=9), "KST")
NAMES = ("bagel", "croissant", "custardcreambread", "pizzabread", "redbeanbread", "saltbread", "soboro", "whitebread")


def records():
    return sorted(ROOT.glob("*/record.json"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def oriented_image(source):
    with Image.open(source) as raw:
        if raw.format not in ("JPEG", "PNG"):
            raise ValueError("Use a JPEG or PNG photograph.")
        return ImageOps.exif_transpose(raw).convert("RGB"), raw.format


def image_hash(image):
    values = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    return sum(int(values[y*9+x] > values[y*9+x+1]) << (y*8+x)
               for y in range(8) for x in range(8))


def register(data, session, source, captured_at=None):
    if not session.strip():
        raise ValueError("Session cannot be empty.")
    image, fmt = oriented_image(io.BytesIO(data))
    sha = hashlib.sha256(data).hexdigest()
    dhash = image_hash(image)
    similar = []
    for path in records():
        old = read(path)
        if old["sha256"] == sha:
            raise ValueError(f"Exact duplicate: {old['id']}")
        distance = (dhash ^ int(old["dhash"],16)).bit_count()
        if distance <= 6:
            similar.append(dict(id=old["id"], same_session=old["session"]==session, distance=distance))
    now = datetime.now(KST)
    identifier = f"{now:%Y%m%d}-{uuid4().hex[:12]}"
    folder = ROOT / identifier
    folder.mkdir(parents=True, exist_ok=False)
    filename = "original.jpg" if fmt == "JPEG" else "original.png"
    (folder/filename).write_bytes(data)
    save(folder/"record.json", dict(id=identifier, session=session, registered_at=now.isoformat(),
                                    captured_at=now.isoformat() if source.startswith("webcam:") else captured_at,
                                    source=source, file=filename, sha256=sha, dhash=f"{dhash:016x}",
                                    size=list(image.size), near_duplicates=similar))
    print(f"Registered {identifier}: {folder}")
    if similar:
        print("Similarity candidates:", similar)
    return identifier


def capture(camera, backend="auto"):
    import cv2

    backends = {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}
    window = "BAKEVISION: SPACE capture / ESC cancel"
    for name in backends if backend == "auto" else (backend,):
        device = cv2.VideoCapture(camera, backends[name])
        try:
            if not device.isOpened():
                continue
            device.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            device.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, frame = device.read()
            if not ok or frame is None:
                continue
            print(f"Camera {camera} ({name}): {frame.shape[1]}x{frame.shape[0]}")
            return preview_camera(device, frame, window)
        finally:
            device.release()
    raise RuntimeError(f"Camera {camera} ({backend}) could not provide a frame. "
                       "Check Windows Camera and close other camera apps before retrying.")


def preview_camera(device, frame, window):
    import cv2

    try:
        while True:
            cv2.imshow(window, frame)
            key = cv2.waitKey(20) & 255
            if key == 32:
                ok, encoded = cv2.imencode(".png", frame)
                if not ok:
                    raise RuntimeError("Could not encode camera frame.")
                return encoded.tobytes()
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
            ok, frame = device.read()
            if not ok or frame is None:
                raise RuntimeError("The camera stopped sending frames. Reopen capture to try again.")
    finally:
        cv2.destroyWindow(window)


def label(identifier):
    import tkinter as tk
    from tkinter import messagebox, simpledialog
    from PIL import ImageTk

    record_path = next((path for path in records() if path.parent.name == identifier), None)
    if record_path is None:
        raise ValueError(f"Unknown tray ID: {identifier}")
    record = read(record_path)
    annotation = record_path.with_name("labels.json")
    objects = read(annotation)["objects"] if annotation.exists() else []
    image, _ = oriented_image(record_path.with_name(record["file"]))
    window = tk.Tk()
    window.title(f"BAKEVISION label | {identifier}")
    width, height = image.size
    image.thumbnail((min(1100, window.winfo_screenwidth()-140), min(720, window.winfo_screenheight()-240)))
    sx, sy = width/image.width, height/image.height
    preview = ImageTk.PhotoImage(image)
    canvas = tk.Canvas(window,width=image.width,height=image.height)
    canvas.pack()
    selected = tk.StringVar(value=NAMES[0])
    editing = tk.IntVar(value=0)
    controls = tk.Frame(window)
    controls.pack()
    tk.OptionMenu(controls,selected,*NAMES,"unsupported").pack(side="left")
    tk.Label(controls,text="Box number (0 = new)").pack(side="left")
    box_number = tk.Spinbox(controls,from_=0,to=0,width=4,textvariable=editing)
    box_number.pack(side="left")
    help_text = tk.Label(window,text="Drag to add or replace a box. Choose its product before dragging.")
    help_text.pack()
    quantities = tk.Label(window)
    quantities.pack()

    def redraw():
        canvas.delete("all")
        canvas.create_image(0,0,anchor="nw",image=preview)
        box_number.configure(to=len(objects))
        quantities.configure(text=f"{len(objects)} total | " + ", ".join(
            f"{name}: {count}" for name,count in Counter(obj["name"] for obj in objects).items()))
        for i,obj in enumerate(objects,1):
            x,y,x2,y2 = obj["box"]
            color = "#ffb86c" if obj["class"] is None else "#50fa7b"
            canvas.create_rectangle(x/sx,y/sy,x2/sx,y2/sy,outline=color,width=2)
            canvas.create_text(x/sx+3,y/sy+3,text=f"{i}. {obj['name']}",anchor="nw",fill=color)

    def target():
        try:
            index = editing.get()
            if 0 <= index <= len(objects):
                return index
        except tk.TclError:
            pass
        messagebox.showerror("Invalid box number",f"Choose a number from 0 to {len(objects)}.",parent=window)
        return None

    drag = []
    def start(event):
        drag[:] = [event.x,event.y]

    def finish(event):
        if not drag:
            return
        x,y = drag
        drag.clear()
        left,right = sorted((max(0,min(width,round(x*sx))),max(0,min(width,round(event.x*sx)))))
        top,bottom = sorted((max(0,min(height,round(y*sy))),max(0,min(height,round(event.y*sy)))))
        if right-left < 2 or bottom-top < 2:
            return
        index = target()
        if index is None:
            return
        name = selected.get()
        cls = NAMES.index(name) if name in NAMES else None
        if cls is None:
            name = simpledialog.askstring("Unsupported bread","Exact product name (e.g. chocolate_muffin)",parent=window)
            if not name or not name.strip() or name.strip() in NAMES:
                return
            name = name.strip()
        obj = dict(box=[left,top,right,bottom],name=name,**{"class":cls})
        if index:
            objects[index-1] = obj
        else:
            objects.append(obj)
        redraw()

    def undo():
        if objects:
            objects.pop()
            editing.set(0)
            redraw()

    def delete():
        index = target()
        if index:
            del objects[index-1]
            editing.set(0)
            redraw()

    def commit():
        if not messagebox.askyesno("Complete labels", f"Save all {len(objects)} individual objects?", parent=window):
            return
        save(annotation,dict(tray_id=identifier,complete=True,objects=objects,
                             counts=dict(Counter(obj["name"] for obj in objects))))
        window.destroy()

    canvas.bind("<ButtonPress-1>",start)
    canvas.bind("<ButtonRelease-1>",finish)
    tk.Button(controls,text="Undo last box",command=undo).pack(side="left")
    tk.Button(controls,text="Delete selected",command=delete).pack(side="left")
    tk.Button(controls,text="Save complete",command=commit).pack(side="left")
    if record["near_duplicates"]:
        help_text.configure(text="Review near duplicates before including this tray in the evaluation.")
    redraw()
    window.mainloop()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    photos = sub.add_parser("import")
    photos.add_argument("photo",type=Path)
    photos.add_argument("--session",required=True)
    photos.add_argument("--captured-at",required=True,type=datetime.fromisoformat)
    webcam = sub.add_parser("capture")
    webcam.add_argument("--camera",type=int,default=0)
    webcam.add_argument("--backend",choices=("auto","dshow","msmf"),default="auto")
    webcam.add_argument("--session",required=True)
    annotate = sub.add_parser("label")
    annotate.add_argument("id")
    sub.add_parser("list")
    args = cli.parse_args()
    if args.action == "capture":
        data = capture(args.camera,args.backend)
        if data is not None:
            register(data,args.session,f"webcam:{args.camera}")
    elif args.action == "import":
        project = Path(__file__).resolve().parents[2]
        protected = (project/"data", project/"artifacts", project/"test_images", project/"experiments")
        if any(args.photo.resolve().is_relative_to(folder) for folder in protected):
            raise ValueError("Import a newly captured real tray photo outside the existing dataset and experiment folders.")
        register(args.photo.read_bytes(),args.session,args.photo.name,args.captured_at.isoformat())
    elif args.action == "label":
        label(args.id)
    else:
        paths = records()
        if not paths:
            print("No registered real tray images.")
        for path in paths:
            row = read(path)
            ann = path.with_name("labels.json")
            print(row["id"],row["session"],row["captured_at"],f"near={row['near_duplicates']}",
                  f"counts={dict(Counter(x['name'] for x in read(ann)['objects']))}" if ann.exists() else "unlabeled")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None
