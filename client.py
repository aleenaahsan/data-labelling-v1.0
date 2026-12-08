"""
Auto Labelling Tool for Object Detection (labelme-style UI)

Features
  - Load: single image, folder of images, or a video (frames are extracted)
  - Draw / edit / delete bounding boxes by hand
  - Auto-label with a vision-language model on a server (you type the categories)
  - Save as YOLO, Pascal VOC (R-CNN) and COCO JSON (R-CNN)

Install:  pip install pillow opencv-python requests pyyaml tqdm

Two ways to run it:
  1) Window (GUI):
       python labeller.py

  2) Command line (no window, does the same job as client.py):
       python labeller.py --source ./input_images --query "car, person"
                          --output ./dataset --format yolo
                          --server http://127.0.0.1:8080
"""

import os
import sys
import json
import shutil
import argparse
import queue
import threading
from pathlib import Path
import xml.etree.ElementTree as ET
from io import BytesIO

try:                                   # the window part needs tkinter,
    import tkinter as tk               # the command-line part does not
    from tkinter import filedialog, messagebox, simpledialog, ttk
except ImportError:
    tk = None

import cv2
import requests
from PIL import Image, ImageDraw, ImageFont

try:
    from PIL import ImageTk
except ImportError:
    ImageTk = None

try:
    from tqdm import tqdm              # progress bar (optional)
except ImportError:
    def tqdm(items, **kwargs):
        return items

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
COLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
          "#008080", "#9a6324", "#800000", "#808000", "#000075"]


class LabelTool:
    def __init__(self, root):
        self.root = root
        root.title("Auto Label Tool")
        root.geometry("1200x700")

        # ---------- data ----------
        self.images = []            # list of image paths
        self.index = -1             # current image index
        self.annos = {}             # path -> [{"label", "box":[x1,y1,x2,y2], "auto"}]
        self.classes = []           # class names (order = class id)
        self.pil = None             # current PIL image
        self.selected = None        # selected box index
        self.mode = "draw"          # "draw" or "select"
        self.start = None           # mouse start point while drawing
        self.last_label = ""

        # ---------- background auto-label job ----------
        self.busy = False           # True while a job is running
        self.cancel_event = None    # set() to stop the job
        self.results = None         # queue: worker thread -> window
        self.job = {}               # progress counters
        self.auto_done = set()      # paths that already got auto labels

        # ---------- settings ----------
        self.server_url = tk.StringVar(value="http://10.1.1.212:8080")
        self.categories = tk.StringVar(value="")      # e.g. "car, person, dog"
        self.out_dir = tk.StringVar(value=os.path.abspath("labels_output"))
        self.save_yolo = tk.BooleanVar(value=True)
        self.save_voc = tk.BooleanVar(value=True)
        self.save_coco = tk.BooleanVar(value=True)
        self.save_annotated = tk.BooleanVar(value=True)   # annotated images (boxes drawn)

        self.build_menu()
        self.build_ui()
        self.bind_keys()
        root.protocol("WM_DELETE_WINDOW", self.on_close)

    # =====================================================
    #  UI
    # =====================================================
    def build_menu(self):
        bar = tk.Menu(self.root)

        f = tk.Menu(bar, tearoff=0)
        f.add_command(label="Open Image", command=self.open_image)
        f.add_command(label="Open Directory", command=self.open_dir)
        f.add_command(label="Open Video", command=self.open_video)
        f.add_separator()
        f.add_command(label="Save (Ctrl+S)", command=self.save_all)
        bar.add_cascade(label="File", menu=f)

        a = tk.Menu(bar, tearoff=0)
        a.add_command(label="Auto-label current image", command=self.auto_label_current)
        a.add_command(label="Auto-label ALL images", command=self.auto_label_all)
        bar.add_cascade(label="Auto Label", menu=a)

        s = tk.Menu(bar, tearoff=0)
        s.add_command(label="Server & Save Settings...", command=self.open_settings)
        bar.add_cascade(label="Setup", menu=s)

        self.root.config(menu=bar)

    def build_ui(self):
        # status bar (packed first so it always stays visible)
        self.status = tk.Label(self.root, text="Open an image, folder or video to start",
                               anchor="w", relief="sunken")
        self.status.pack(side="bottom", fill="x")
        self.progress = ttk.Progressbar(self.root, mode="determinate")
        self.progress.pack(side="bottom", fill="x")

        # left toolbar
        left = tk.Frame(self.root, width=130, padx=5, pady=5)
        left.pack(side="left", fill="y")
        buttons = [
            ("Open Image", self.open_image),
            ("Open Dir", self.open_dir),
            ("Open Video", self.open_video),
            ("Create Box (N)", lambda: self.set_mode("draw")),
            ("Edit Box (E)", lambda: self.set_mode("select")),
            ("Delete Box", self.delete_box),
            ("Auto Label", self.auto_label_current),
            ("Auto Label All", self.auto_label_all),
            ("Cancel Auto (Esc)", self.cancel_auto_label),
            ("Prev (A)", self.prev_image),
            ("Next (D)", self.next_image),
            ("Save (Ctrl+S)", self.save_all),
            ("Settings", self.open_settings),
        ]
        for text, cmd in buttons:
            tk.Button(left, text=text, command=cmd, width=14).pack(pady=2)

        # right panels
        right = tk.Frame(self.root, width=220, padx=5, pady=5)
        right.pack(side="right", fill="y")
        tk.Label(right, text="Boxes").pack()
        self.box_list = tk.Listbox(right, height=12, exportselection=False)
        self.box_list.pack(fill="x")
        self.box_list.bind("<<ListboxSelect>>", self.on_box_select)
        self.box_list.bind("<Double-Button-1>", self.rename_box)

        tk.Label(right, text="Files").pack(pady=(10, 0))
        self.file_list = tk.Listbox(right, exportselection=False)
        self.file_list.pack(fill="both", expand=True)
        self.file_list.bind("<<ListboxSelect>>", self.on_file_select)

        # center: categories strip on top, canvas below
        center = tk.Frame(self.root)
        center.pack(side="left", fill="both", expand=True)

        strip = tk.Frame(center, padx=6, pady=6)
        strip.pack(side="top", fill="x")
        tk.Label(strip, text="Categories:").pack(side="left")
        tk.Entry(strip, textvariable=self.categories).pack(side="left", fill="x", expand=True, padx=6)
        tk.Label(strip, text="comma separated, e.g. car, person", fg="gray").pack(side="left")

        self.canvas = tk.Canvas(center, bg="#303030", cursor="cross")
        self.canvas.pack(side="top", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<ButtonPress-1>", self.mouse_down)
        self.canvas.bind("<B1-Motion>", self.mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.mouse_up)

    def bind_keys(self):
        self.root.bind("<Control-s>", lambda e: self.save_all())
        self.root.bind("a", lambda e: self.prev_image())
        self.root.bind("d", lambda e: self.next_image())
        self.root.bind("n", lambda e: self.set_mode("draw"))
        self.root.bind("e", lambda e: self.set_mode("select"))
        self.root.bind("<Delete>", lambda e: self.delete_box())
        self.root.bind("<Escape>", lambda e: self.cancel_auto_label())

    def set_status(self, text):
        self.status.config(text=text)
        self.root.update_idletasks()

    def set_mode(self, mode):
        self.mode = mode
        self.canvas.config(cursor="cross" if mode == "draw" else "arrow")
        self.set_status("Mode: " + ("Create Box" if mode == "draw" else "Edit Box"))

    # =====================================================
    #  Loading images / folder / video
    # =====================================================
    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if path:
            self.set_images([path])

    def open_dir(self):
        folder = filedialog.askdirectory()
        if not folder:
            return
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXT))
        if not files:
            messagebox.showinfo("Empty", "No images found in that folder.")
            return
        self.set_images([os.path.join(folder, f) for f in files])

    def open_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return
        step = simpledialog.askinteger("Frame step", "Save every N-th frame:",
                                       initialvalue=10, minvalue=1, parent=self.root)
        if not step:
            return

        # extract frames into a folder next to the video
        name = os.path.splitext(os.path.basename(path))[0]
        frame_dir = os.path.join(os.path.dirname(path), name + "_frames")
        os.makedirs(frame_dir, exist_ok=True)

        cap = cv2.VideoCapture(path)
        count, saved = 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if count % step == 0:
                cv2.imwrite(os.path.join(frame_dir, f"{name}_{count:06d}.jpg"), frame)
                saved += 1
                self.set_status(f"Extracting frames... {saved}")
            count += 1
        cap.release() #release the video source

        files = sorted(os.listdir(frame_dir))
        self.set_images([os.path.join(frame_dir, f) for f in files])
        self.set_status(f"Extracted {saved} frames to {frame_dir}")

    def set_images(self, paths):
        self.images = paths
        self.file_list.delete(0, "end")
        for p in paths:
            self.file_list.insert("end", os.path.basename(p))
        self.load_image(0)

    def load_image(self, i):
        if not (0 <= i < len(self.images)):
            return
        self.index = i
        self.pil = Image.open(self.images[i]).convert("RGB")
        self.selected = None
        self.file_list.selection_clear(0, "end")
        self.file_list.selection_set(i)
        self.file_list.see(i)
        self.refresh_box_list()
        self.redraw()
        self.set_status(f"{i + 1}/{len(self.images)}  {self.images[i]}")

    def prev_image(self):
        self.load_image(self.index - 1)

    def next_image(self):
        self.load_image(self.index + 1)

    def on_file_select(self, event):
        sel = self.file_list.curselection()
        if sel and sel[0] != self.index:
            self.load_image(sel[0])

    # =====================================================
    #  Drawing
    # =====================================================
    def cur_annos(self):
        if self.index < 0:
            return []
        return self.annos.setdefault(self.images[self.index], [])

    def color_of(self, label):
        if label not in self.classes:
            self.classes.append(label)
        return COLORS[self.classes.index(label) % len(COLORS)]

    def redraw(self):
        self.canvas.delete("all")
        if self.pil is None:
            return
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        iw, ih = self.pil.size
        self.scale = min(cw / iw, ch / ih)
        nw, nh = max(1, int(iw * self.scale)), max(1, int(ih * self.scale))
        self.offx, self.offy = (cw - nw) // 2, (ch - nh) // 2

        self.tk_img = ImageTk.PhotoImage(self.pil.resize((nw, nh)))
        self.canvas.create_image(self.offx, self.offy, anchor="nw", image=self.tk_img)

        for i, a in enumerate(self.cur_annos()):
            x1, y1 = self.to_canvas(a["box"][0], a["box"][1])
            x2, y2 = self.to_canvas(a["box"][2], a["box"][3])
            color = "white" if i == self.selected else self.color_of(a["label"])
            width = 3 if i == self.selected else 2
            self.canvas.create_rectangle(x1, y1, x2, y2, outline=color, width=width)
            self.canvas.create_text(x1 + 3, y1 + 2, anchor="nw", text=a["label"],
                                    fill=color, font=("Arial", 10, "bold"))

    def to_canvas(self, x, y):
        return x * self.scale + self.offx, y * self.scale + self.offy

    def to_image(self, x, y):
        ix = (x - self.offx) / self.scale
        iy = (y - self.offy) / self.scale
        w, h = self.pil.size
        return min(max(ix, 0), w), min(max(iy, 0), h)   # keep inside image

    def mouse_down(self, e):
        if self.pil is None:
            return
        if self.mode == "draw":
            self.start = (e.x, e.y)
        else:  # select: pick the smallest box under the mouse
            ix, iy = self.to_image(e.x, e.y)
            best, best_area = None, None
            for i, a in enumerate(self.cur_annos()):
                x1, y1, x2, y2 = a["box"]
                if x1 <= ix <= x2 and y1 <= iy <= y2:
                    area = (x2 - x1) * (y2 - y1)
                    if best is None or area < best_area:
                        best, best_area = i, area
            self.selected = best
            self.refresh_box_list()
            self.redraw()

    def mouse_move(self, e):
        if self.mode == "draw" and self.start:
            self.canvas.delete("tmp")
            self.canvas.create_rectangle(self.start[0], self.start[1], e.x, e.y,
                                         outline="yellow", width=2, tags="tmp")

    def mouse_up(self, e):
        if self.mode != "draw" or not self.start:
            return
        x1, y1 = self.to_image(*self.start)
        x2, y2 = self.to_image(e.x, e.y)
        self.start = None
        self.canvas.delete("tmp")
        if abs(x2 - x1) < 5 or abs(y2 - y1) < 5:
            return  # too small, ignore

        label = simpledialog.askstring("Label", "Class name:", initialvalue=self.last_label,
                                       parent=self.root)
        if not label:
            return
        self.last_label = label
        self.cur_annos().append({"label": label.strip(),
                                 "box": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)],
                                 "auto": False})
        self.refresh_box_list()
        self.redraw()

    # =====================================================
    #  Box list
    # =====================================================
    def refresh_box_list(self):
        self.box_list.delete(0, "end")
        for a in self.cur_annos():
            self.box_list.insert("end", a["label"])
        if self.selected is not None and self.selected < len(self.cur_annos()):
            self.box_list.selection_set(self.selected)

    def on_box_select(self, event):
        sel = self.box_list.curselection()
        if sel:
            self.selected = sel[0]
            self.redraw()

    def rename_box(self, event):
        if self.selected is None:
            return
        a = self.cur_annos()[self.selected]
        new = simpledialog.askstring("Rename", "New class name:", initialvalue=a["label"],
                                     parent=self.root)
        if new:
            a["label"] = new.strip()
            self.refresh_box_list()
            self.redraw()

    def delete_box(self):
        if self.selected is None:
            return
        del self.cur_annos()[self.selected]
        self.selected = None
        self.refresh_box_list()
        self.redraw()

    # =====================================================
    #  Auto labelling (server)
    # =====================================================
    def get_categories(self):
        """'car, person ,dog' -> ['car', 'person', 'dog']"""
        return [c.strip() for c in self.categories.get().split(",") if c.strip()]

    def detect_url(self):
        url = self.server_url.get().strip().rstrip("/")
        return url if url.endswith("/detect") else url + "/detect"

    @staticmethod
    def post_image(session, url, path, categories):
        """Send ONE image to the server. Runs in the worker thread (no Tk calls here)."""
        with Image.open(path) as src:
            image = src.convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=95)
        buffer.seek(0)
        response = session.post(
            url,
            files={"file": ("image.jpg", buffer, "image/jpeg")},
            data={"categories": ",".join(categories)},
            timeout=600)
        response.raise_for_status() #check whether http request succeeded
        return response.json()["detections"]

    @staticmethod
    def worker(paths, url, categories, cancel, results):
        """Background thread: talks to the server and hands results to the window.
        It never touches Tk widgets or self.annos, which keeps the window responsive."""
        session = requests.Session()
        try:
            for path in paths:
                if cancel.is_set():
                    break
                try:
                    results.put(("ok", path, LabelTool.post_image(session, url, path, categories)))
                except Exception as ex:
                    results.put(("err", path, str(ex)))
        finally:
            session.close()
            results.put(("done", None, None))

    def start_auto_label(self, paths):
        if self.busy:
            messagebox.showinfo("Busy", "Auto-labelling is already running.\nPress Cancel first to stop it.")
            return
        categories = self.get_categories()
        for c in categories:                      # same class ids on every run
            if c not in self.classes:
                self.classes.append(c)

        self.busy = True
        self.cancel_event = threading.Event()
        self.results = queue.Queue()
        self.job = {"total": len(paths), "done": 0, "ok": 0, "failed": 0,
                    "found": 0, "streak": 0, "last_error": "", "aborted": False}
        self.progress.config(maximum=max(1, len(paths)), value=0)
        self.set_status(f"Auto-labelling 0/{len(paths)} ...")

        threading.Thread(
            target=self.worker,
            args=(list(paths), self.detect_url(), categories, self.cancel_event, self.results),
            daemon=True).start()
        self.root.after(50, self.poll_results)

    def poll_results(self):
        """Runs on the window thread every 50 ms: collects finished images from the worker."""
        job = self.job
        finished = False
        for _ in range(20):                       # a few per tick keeps the window smooth
            try:
                kind, path, data = self.results.get_nowait()
            except queue.Empty:
                break
            if kind == "done":
                finished = True
                break
            job["done"] += 1
            if kind == "ok":
                self.apply_detections(path, data)
                job["ok"] += 1
                job["found"] += len(data)
                job["streak"] = 0
            else:
                job["failed"] += 1
                job["streak"] += 1
                job["last_error"] = f"{os.path.basename(path)}: {data}"
                if job["streak"] >= 5 and not self.cancel_event.is_set():
                    job["aborted"] = True         # server is probably down: stop, do not spam errors
                    self.cancel_event.set()

        self.progress.config(value=job["done"])
        if not finished:
            self.set_status(f"Auto-labelling {job['done']}/{job['total']}   "
                            f"(found {job['found']} objects, {job['failed']} failed)   - press Esc to cancel")
            self.root.after(50, self.poll_results)
        else:
            self.finish_auto_label()

    def apply_detections(self, path, dets):
        boxes = self.annos.setdefault(path, [])
        boxes[:] = [b for b in boxes if not b["auto"]]      # remove old auto boxes, keep manual ones
        for d in dets:
            boxes.append({"label": d["label"], "box": [float(v) for v in d["bbox"]], "auto": True})
        self.auto_done.add(path)
        self.autosave_annotated(path, boxes)
        if self.index >= 0 and self.images[self.index] == path:   # image on screen -> show new boxes
            self.selected = None
            self.refresh_box_list()
            self.redraw()

    def finish_auto_label(self):
        job = self.job
        self.busy = False
        cancelled = self.cancel_event.is_set() and not job["aborted"]
        summary = (f"{job['ok']} images labelled, {job['found']} objects found, "
                   f"{job['failed']} failed")
        if self.save_annotated.get() and job["found"]:
            summary += f"  |  annotated images in {self.annotated_dir()}"

        if job["aborted"]:
            self.set_status("Stopped: server not responding.  " + summary)
            messagebox.showerror(
                "Server not responding",
                "Auto-labelling stopped after 5 failures in a row.\n\n"
                f"Last error:\n{job['last_error']}\n\n"
                "Check that server.py is running, then press Auto Label All again. "
                "Images that already finished will be skipped if you choose 'Yes' at the prompt.")
        elif cancelled:
            self.set_status("Cancelled.  " + summary)
        else:
            self.set_status("Finished.  " + summary + "  -  review the boxes, then press Ctrl+S")
            if job["failed"]:
                messagebox.showwarning(
                    "Some images failed",
                    f"{job['failed']} of {job['total']} images failed.\n\nLast error:\n{job['last_error']}")

    def cancel_auto_label(self):
        if self.busy and self.cancel_event is not None:
            self.cancel_event.set()
            self.set_status("Cancelling after the current image ...")

    def on_close(self):
        if self.cancel_event is not None:
            self.cancel_event.set()
        self.root.destroy()

    def categories_ok(self):
        # Prompt every time Auto Label or Auto Label All is pressed.
        # Pre-fill the dialog from the existing categories field.
        entered = simpledialog.askstring(
            "Auto Label Categories",
            "Enter the objects to locate, separated by commas:",
            initialvalue=self.categories.get(),
            parent=self.root
        )
        if entered is None:  # user cancelled
            return False

        self.categories.set(entered)
        if not self.get_categories():
            messagebox.showinfo(
                "Categories needed",
                "Enter at least one category, for example: car, person, dog"
            )
            return False
        return True

    def auto_label_current(self):
        if self.index < 0:
            messagebox.showinfo("No image", "Open an image or folder first.")
            return
        if self.busy or not self.categories_ok():
            if self.busy:
                messagebox.showinfo("Busy", "Auto-labelling is already running.\nPress Cancel first to stop it.")
            return
        self.start_auto_label([self.images[self.index]])

    def auto_label_all(self):
        if not self.images:
            messagebox.showinfo("No images", "Open an image, folder or video first.")
            return
        if self.busy:
            messagebox.showinfo("Busy", "Auto-labelling is already running.\nPress Cancel first to stop it.")
            return
        if not self.categories_ok():
            return
        paths = list(self.images)
        finished = [p for p in paths if p in self.auto_done]
        if finished and len(finished) < len(paths):
            if messagebox.askyesno(
                    "Resume?",
                    f"{len(finished)} of {len(paths)} images were already auto-labelled.\n\n"
                    "Yes = label only the remaining images\n"
                    "No  = redo every image"):
                paths = [p for p in paths if p not in self.auto_done]
        self.start_auto_label(paths)

    # =====================================================
    #  Saving  (YOLO / Pascal VOC / COCO)
    # =====================================================
    def save_all(self):
        items = [(p, b) for p, b in self.annos.items() if b]
        if not items:
            messagebox.showinfo("Nothing to save", "There are no boxes yet.")
            return
        for p, b in items:                       # make sure every label has a class id
            for a in b:
                if a["label"] not in self.classes:
                    self.classes.append(a["label"])

        out = self.out_dir.get()
        if self.save_yolo.get():
            self.export_yolo(items, os.path.join(out, "yolo"))
        if self.save_voc.get():
            self.export_voc(items, os.path.join(out, "voc"))
        if self.save_coco.get():
            self.export_coco(items, os.path.join(out, "coco"))
        if self.save_annotated.get():
            self.export_annotated(items, os.path.join(out, "annotated"))
        self.set_status(f"Saved {len(items)} images to {out}")
        messagebox.showinfo("Saved", f"Saved {len(items)} images to:\n{out}")

    # =====================================================
    #  Annotated images (boxes drawn on a copy of the image)
    # =====================================================
    def annotated_dir(self):
        return os.path.join(self.out_dir.get(), "annotated")

    def draw_annotated(self, path, boxes):
        """Return a copy of the image with every box and label drawn on it."""
        try:
            font = ImageFont.truetype("arial.ttf", 18)
        except OSError:
            font = ImageFont.load_default()
        with Image.open(path) as src:
            img = src.convert("RGB")
        draw = ImageDraw.Draw(img)
        for a in boxes:
            if a["label"] not in self.classes:
                self.classes.append(a["label"])
            color = COLORS[self.classes.index(a["label"]) % len(COLORS)]
            x1, y1, x2, y2 = a["box"]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            draw.text((x1 + 3, max(0, y1 - 22)), a["label"], fill=color, font=font)
        return img

    def write_annotated(self, path, boxes, folder):
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, os.path.basename(path))
        if boxes:
            self.draw_annotated(path, boxes).save(target, quality=95)
        elif os.path.exists(target):          # all boxes deleted -> remove stale file
            os.remove(target)

    def autosave_annotated(self, path, boxes):
        """Runs right after auto-labelling. Never lets a save problem break labelling."""
        if not self.save_annotated.get():
            return
        try:
            self.write_annotated(path, boxes, self.annotated_dir())
        except Exception as ex:
            self.set_status(f"Could not save annotated image: {ex}")

    def export_annotated(self, items, folder):
        for path, boxes in items:
            self.write_annotated(path, boxes, folder)

    def export_yolo(self, items, folder):
        os.makedirs(folder, exist_ok=True)
        for path, boxes in items:
            w, h = Image.open(path).size
            name = os.path.splitext(os.path.basename(path))[0]
            shutil.copy2(path, folder)           # YOLO wants the image next to its .txt
            with open(os.path.join(folder, name + ".txt"), "w") as f:
                for a in boxes:
                    x1, y1, x2, y2 = a["box"]
                    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                    bw, bh = (x2 - x1) / w, (y2 - y1) / h
                    f.write(f"{self.classes.index(a['label'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        with open(os.path.join(folder, "classes.txt"), "w") as f:
            f.write("\n".join(self.classes))

    def export_voc(self, items, folder):
        os.makedirs(folder, exist_ok=True)
        for path, boxes in items:
            w, h = Image.open(path).size
            root = ET.Element("annotation")
            ET.SubElement(root, "filename").text = os.path.basename(path)
            size = ET.SubElement(root, "size")
            ET.SubElement(size, "width").text = str(w)
            ET.SubElement(size, "height").text = str(h)
            ET.SubElement(size, "depth").text = "3"
            for a in boxes:
                obj = ET.SubElement(root, "object")
                ET.SubElement(obj, "name").text = a["label"]
                bb = ET.SubElement(obj, "bndbox")
                for tag, v in zip(("xmin", "ymin", "xmax", "ymax"), a["box"]):
                    ET.SubElement(bb, tag).text = str(int(round(v)))
            name = os.path.splitext(os.path.basename(path))[0]
            ET.ElementTree(root).write(os.path.join(folder, name + ".xml"))

    def export_coco(self, items, folder):
        os.makedirs(folder, exist_ok=True)
        data = {"images": [], "annotations": [],
                # ids start at 1 because R-CNN models use 0 for background
                "categories": [{"id": i + 1, "name": c} for i, c in enumerate(self.classes)]}
        ann_id = 1
        for img_id, (path, boxes) in enumerate(items, start=1):
            w, h = Image.open(path).size
            data["images"].append({"id": img_id, "file_name": os.path.basename(path),
                                   "width": w, "height": h})
            for a in boxes:
                x1, y1, x2, y2 = a["box"]
                data["annotations"].append({
                    "id": ann_id, "image_id": img_id,
                    "category_id": self.classes.index(a["label"]) + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],        # COCO = x, y, width, height
                    "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
                ann_id += 1
        with open(os.path.join(folder, "annotations.json"), "w") as f:
            json.dump(data, f, indent=2)

    # =====================================================
    #  Settings window
    # =====================================================
    def open_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.geometry("640x220")

        tk.Label(win, text="Server URL").grid(row=0, column=0, sticky="w", padx=8, pady=6)
        tk.Entry(win, textvariable=self.server_url, width=40).grid(row=0, column=1, columnspan=2)

        tk.Label(win, text="Output folder").grid(row=1, column=0, sticky="w", padx=8, pady=6)
        tk.Entry(win, textvariable=self.out_dir, width=32).grid(row=1, column=1)
        tk.Button(win, text="Browse", command=self.pick_out_dir).grid(row=1, column=2)

        tk.Label(win, text="Save formats").grid(row=2, column=0, sticky="w", padx=8, pady=6)
        box = tk.Frame(win)
        box.grid(row=2, column=1, columnspan=2, sticky="w")
        tk.Checkbutton(box, text="YOLO", variable=self.save_yolo).pack(side="left")
        tk.Checkbutton(box, text="Pascal VOC (R-CNN)", variable=self.save_voc).pack(side="left")
        tk.Checkbutton(box, text="COCO (R-CNN)", variable=self.save_coco).pack(side="left")
        tk.Checkbutton(box, text="Annotated images (auto)", variable=self.save_annotated).pack(side="left")

        self.test_label = tk.Label(win, text="")
        self.test_label.grid(row=3, column=1, sticky="w", pady=6)
        tk.Button(win, text="Test connection", command=self.test_server).grid(row=4, column=1, sticky="w")
        tk.Button(win, text="Close", command=win.destroy).grid(row=4, column=2)

    def pick_out_dir(self):
        d = filedialog.askdirectory()
        if d:
            self.out_dir.set(d)

    def test_server(self):
        base = self.server_url.get().strip().rstrip("/")
        if base.endswith("/detect"):
            base = base[:-len("/detect")]
        try:
            # LocateAnything exposes its health information at GET /
            response = requests.get(base + "/", timeout=10)
            response.raise_for_status()
            details = response.json()
            model = details.get("model", "LocateAnything")
            self.test_label.config(text=f"Connected: {model}", fg="green")
        except Exception as ex:
            self.test_label.config(text=f"Failed: {ex}"[:60], fg="red")


# =========================================================
#  Command-line mode  (does the same job as client.py)
# =========================================================
DEFAULT_SERVER = "http://10.1.1.212:8080"
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")


def cli_detect(server_url, image, categories):
    """Send one PIL image to the server, return the list of detections."""
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    buffer.seek(0)
    response = requests.post(
        server_url + "/detect",
        files={"file": ("image.jpg", buffer, "image/jpeg")},
        data={"categories": ",".join(categories)},
        timeout=600)
    response.raise_for_status()
    return response.json()["detections"]


def cli_draw(image, detections):
    """Draw green boxes so you can check the quality by eye."""
    draw = ImageDraw.Draw(image)
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)
        draw.text((x1, max(0, y1 - 20)), d["label"], fill="lime")
    return image


def cli_items(path, every):
    """Yield (image, frame_index, timestamp) from an image or a video."""
    if path.suffix.lower() in IMAGE_EXT:
        with Image.open(path) as img:
            yield img.convert("RGB"), None, None
        return

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"Cannot open video: {path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % every == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yield Image.fromarray(rgb), idx, idx / fps
            idx += 1
    finally:
        cap.release()


def cli_find_files(source):
    """One file, or every image/video inside a folder."""
    source = Path(source)
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXT + VIDEO_EXT)


def run_cli():
    parser = argparse.ArgumentParser(
        description="Auto-label images/videos with the LocateAnything server.")
    parser.add_argument("--source", required=True, help="image, video or folder")
    parser.add_argument("--query", required=True, help='categories, e.g. "car, person"')
    parser.add_argument("--output", default="dataset")
    parser.add_argument("--format", choices=["yolo", "coco"], default="yolo")
    parser.add_argument("--every", type=int, default=30,
                        help="use every Nth video frame")
    parser.add_argument("--server", default=DEFAULT_SERVER,
                        help="server address, default " + DEFAULT_SERVER)
    args = parser.parse_args()

    server = args.server.strip().rstrip("/")
    if server.endswith("/detect"):
        server = server[:-len("/detect")]

    # ---- 1. is the server alive? ----
    try:
        r = requests.get(server + "/", timeout=10)
        r.raise_for_status()
        print("Connected to server:", r.json())
    except requests.RequestException as ex:
        sys.exit(f"Cannot connect to the server at {server}\n{ex}")

    # ---- 2. categories and files ----
    categories = [c.strip() for c in args.query.split(",") if c.strip()]
    if not categories:
        sys.exit("Give at least one category in --query")
    class_ids = {name: i for i, name in enumerate(categories)}

    if not Path(args.source).exists():
        sys.exit(f"Source not found: {args.source}")
    files = cli_find_files(args.source)
    if not files:
        sys.exit("No supported images or videos found.")

    # ---- 3. output folders ----
    out = Path(args.output)
    image_dir, label_dir, annotated_dir = out / "images", out / "labels", out / "annotated"
    for d in (image_dir, label_dir, annotated_dir):
        d.mkdir(parents=True, exist_ok=True)

    coco_images, coco_annotations = [], []
    image_id, ann_id = 0, 0

    # ---- 4. label everything ----
    for path in files:
        print(f"\nProcessing: {path}")
        for image, frame_idx, timestamp in tqdm(cli_items(path, max(1, args.every))):
            image_id += 1
            try:
                dets = cli_detect(server, image, categories)
            except Exception as ex:
                print(f"  Skipped one image ({ex})")
                continue
            if not dets:
                continue

            name = f"image_{image_id:07d}"
            image.save(image_dir / (name + ".jpg"), quality=95)
            cli_draw(image.copy(), dets).save(annotated_dir / (name + ".jpg"), quality=95)

            w, h = image.size
            yolo_lines = []
            for d in dets:
                x1, y1, x2, y2 = d["bbox"]
                cid = class_ids[d["label"]]
                # YOLO = class, center x, center y, width, height (fractions 0-1)
                yolo_lines.append(f"{cid} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                                  f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                ann_id += 1
                coco_annotations.append({
                    "id": ann_id, "image_id": image_id, "category_id": cid + 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],      # COCO = x, y, width, height
                    "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})

            if args.format == "yolo":
                (label_dir / (name + ".txt")).write_text("\n".join(yolo_lines))

            coco_images.append({"id": image_id, "file_name": f"images/{name}.jpg",
                                "width": w, "height": h, "source": str(path),
                                "frame_index": frame_idx, "timestamp": timestamp})

    # ---- 5. write the dataset description ----
    if args.format == "yolo":
        import yaml
        with open(out / "data.yaml", "w") as f:
            yaml.safe_dump({"path": str(out.resolve()), "train": "images", "val": "images",
                            "nc": len(categories), "names": categories},
                           f, sort_keys=False)
    else:
        coco = {"images": coco_images, "annotations": coco_annotations,
                "categories": [{"id": i + 1, "name": c} for i, c in enumerate(categories)]}
        with open(out / "annotations.json", "w") as f:
            json.dump(coco, f, indent=2)

    print("\nDataset generation completed!")
    print(f"Images: {len(coco_images)}")
    print(f"Annotations: {len(coco_annotations)}")
    print(f"Output: {out.resolve()}")


def run_gui():
    if tk is None or ImageTk is None:
        sys.exit("tkinter is not installed, so the window cannot open.\n"
                 "Use the command-line mode instead (see: python labeller.py --help)")
    root = tk.Tk()
    LabelTool(root)
    root.mainloop()


if __name__ == "__main__":
    if len(sys.argv) > 1:      # options given -> command-line mode
        run_cli()
    else:                      # no options    -> open the window
        run_gui()