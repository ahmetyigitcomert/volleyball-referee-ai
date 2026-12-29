"""Referee panel: open a rally clip or a whole match video, the system decides IN / OUT / BELIRSIZ,
the referee confirms or overrides.

  python panel.py                    empty panel
  python panel.py <video or folder>  opens it at once (a clip is decided with the settings on the panel)

Input:
  Video aç    a clip (<= LONG_S s) is decided at once. A longer video is taken for a match video: the panel
              offers to cut it into main-camera clips (tools/court_view_clips.py, data/clips/<video>/); a rally
              clip ends where the director cuts away after the point, the form the decision expects.
  Klasör aç   a folder of clips that are already cut.
After cutting or opening a folder the clips are listed below the picture and the court colour is guessed
(the colour whose court is found in the most clip frames). A click on a clip decides it,
"Hepsine karar ver" decides every listed clip and writes runs/panel/batch_<folder>.csv.
Decision: ball detection, trajectory, contact, court and decision in the background (tools/referee.analyse;
the window stays responsive) -> contact frame with the court boundary (green), the ball (red) and a 3x zoom
of the bare ball, next to the decision. "Yavaş tekrar" replays the last second before the contact at 1/4 speed.
The referee confirms the decision or gives IN / OUT, or marks the clip "Top yok" / "Temas yok".
Bar under the picture: click or drag to seek, play / pause, 1 s back / forward; arrow keys step one frame.
Every referee decision is appended to runs/panel/decisions.csv.
Modes: İtiraz (challenge) = a team asked for a review of a rally that ended on the floor; Otomatik = the
system also checks that there was a floor bounce and may answer "no contact".
"""
import csv
import ctypes
import queue
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pipeline.court import COURT_COLOURS, detect_court  # noqa: E402
from tools import court_view_clips as cutter  # noqa: E402
from tools import referee as rf  # noqa: E402

LOG = ROOT / "runs" / "panel" / "decisions.csv"
VIEW_W, VIEW_H = 960, 540
LONG_S = 60  # a longer video is a match video, not a rally clip
COLOURS = {"orange": "Turuncu", "beige": "Bej"}
MODES = {"challenge": "İtiraz (top yere düştü)", "auto": "Otomatik"}
SHORT = {"challenge": "itiraz", "auto": "otomatik"}
TEXT = {"IN": "IN", "OUT": "OUT", "BELIRSIZ": "BELİRSİZ", "NO_CONTACT": "KARAR YOK", "NO_BALL": "KARAR YOK",
        "NO_COURT": "KARAR YOK"}
MARK = {"NO_BALL": "TOP YOK", "NO_CONTACT": "TEMAS YOK"}  # clips the referee marks by hand
WHY = {"NO_CONTACT": "Yere temas bulunamadı.", "NO_BALL": "Temas anında top görünmüyor.",
       "NO_COURT": "Temas karesinde saha bulunamadı (saha rengi doğru mu?).",
       "BELIRSIZ": "Top çizgiye çok yakın: karar hakemin."}
BG = {"IN": "#1e8e3e", "OUT": "#c5221f", "BELIRSIZ": "#e8a400", "NO_BALL": "#555", "NO_CONTACT": "#555"}
DARK = {"bg": "#000000", "box": "#1c1c1c", "hover": "#333333", "line": "#3a3a3a", "text": "#f0f0f0", "dim": "#a8a8a8",
        "off": "#6e6e6e", "sel": "#1f5fae"}
REPLAY_S, REPLAY_SPEED = 1.0, 0.25  # replay the last second before the contact at 1/4 speed
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def zoom_inset(img, src, point, scale, k=3):
    """Paste a k x zoom of src around point (360p px) into the top-right corner of img."""
    h, w = img.shape[:2]
    half = h // 12
    x, y = int(point[0] / scale), int(point[1] / scale)
    pad = cv2.copyMakeBorder(src, half, half, half, half, cv2.BORDER_CONSTANT)
    crop = pad[y:y + 2 * half, x:x + 2 * half]
    z = cv2.resize(crop, (2 * half * k, 2 * half * k), interpolation=cv2.INTER_CUBIC)
    m = h // 54
    cv2.rectangle(z, (0, 0), (z.shape[1] - 1, z.shape[0] - 1), (255, 255, 255), max(h // 270, 2))
    img[m:m + z.shape[0], w - m - z.shape[1]:w - m] = z
    return img


def video_info(path):
    """(frame count, fps, duration s)."""
    cap = cv2.VideoCapture(str(path))
    n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return n, fps, n / fps


def guess_colour(clips, k=6):
    """Court colour whose court is found in the most middle frames of up to k clips; None if in none."""
    found = dict.fromkeys(COURT_COLOURS, 0)
    for p in clips[:: max(len(clips) // k, 1)][:k]:
        n, _, _ = video_info(p)
        f = rf.reader(p)(n // 2)
        if f is not None:
            for c in found:
                found[c] += detect_court(f, c) is not None
    best = max(found, key=found.get)
    return (best if found[best] else None), found


def dark_theme(root):
    """Black interface; "clam" because the Windows ttk theme ignores background colours."""
    c = DARK
    root.configure(bg=c["bg"])
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=c["bg"], foreground=c["text"], bordercolor=c["line"], lightcolor=c["line"],
                 darkcolor=c["line"], troughcolor=c["box"], focuscolor=c["dim"])
    st.configure("TButton", background=c["box"], padding=3)
    st.map("TButton", background=[("disabled", c["bg"]), ("active", c["hover"])], foreground=[("disabled", c["off"])])
    st.configure("TRadiobutton", indicatorbackground=c["box"], indicatorforeground=c["text"])
    st.map("TRadiobutton", background=[("active", c["hover"])], indicatorbackground=[("selected", c["sel"])])
    st.configure("Treeview", background=c["box"], fieldbackground=c["box"], foreground=c["text"])
    st.map("Treeview", background=[("selected", c["sel"])], foreground=[("selected", "white")])
    st.configure("Treeview.Heading", background=c["hover"])
    st.map("Treeview.Heading", background=[("active", c["line"])])
    for w in ("Vertical.TScrollbar", "Horizontal.TScale"):
        st.configure(w, background=c["off"], arrowcolor=c["text"])
        st.map(w, background=[("disabled", c["hover"]), ("active", c["dim"])])
    st.configure("Horizontal.TScale", background=c["dim"])  # the seek handle has to stand out
    if sys.platform == "win32":  # black title bar (Windows 10 2004 and later; ignored by older ones)
        root.update_idletasks()
        ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.windll.user32.GetParent(root.winfo_id()), 20,
                                                   ctypes.byref(ctypes.c_int(1)), 4)


class Panel:
    def __init__(self, root):
        self.root = root
        root.title("Voleybol IN/OUT - Hakem Paneli")
        dark_theme(root)
        self.jobs = queue.Queue()
        self.model = None
        self.busy = False
        self.path = self.res = self.photo = None
        self.dets = {}     # clip -> ball candidates (detection is done once per clip)
        self.results = {}  # (clip, mode, colour) -> decision result
        self.clips = []
        self.playing = None  # id of the running after() loop
        self.cap, self.frame_no, self.frames, self.fps = None, 0, 0, 30.0  # seeking in the open clip

        self.view = tk.Label(root, bg="black", width=VIEW_W, height=VIEW_H)
        self.view.grid(row=0, column=0, padx=8, pady=(8, 4))
        side = ttk.Frame(root, padding=8)
        side.grid(row=0, column=1, rowspan=3, sticky="n")

        ctl = ttk.Frame(root, padding=(8, 0))
        ctl.grid(row=1, column=0, sticky="ew")
        self.b_back = ttk.Button(ctl, text="⏪ 1 s", width=7, command=lambda: self.seek(self.frame_no - round(self.fps)))
        self.b_play = ttk.Button(ctl, text="▶ Oynat", width=10, command=self.play_all)
        self.b_fwd = ttk.Button(ctl, text="1 s ⏩", width=7, command=lambda: self.seek(self.frame_no + round(self.fps)))
        for b in (self.b_back, self.b_play, self.b_fwd):
            b.configure(state="disabled")
            b.pack(side="left", padx=(0, 4))
        self.time = ttk.Label(ctl, text="0,0 / 0,0 s", width=16, anchor="e")
        self.time.pack(side="right")
        self.bar = ttk.Scale(ctl, from_=0, to=1)
        self.bar.pack(side="left", fill="x", expand=True, padx=4)
        for ev in ("<Button-1>", "<B1-Motion>"):
            self.bar.bind(ev, self.drag)
        root.bind("<Left>", lambda e: self.seek(self.frame_no - 1))
        root.bind("<Right>", lambda e: self.seek(self.frame_no + 1))

        row = ttk.Frame(side)
        row.pack(fill="x")
        self.b_video = ttk.Button(row, text="Video aç", command=self.open_video)
        self.b_video.pack(side="left", expand=True, fill="x")
        self.b_folder = ttk.Button(row, text="Klasör aç", command=self.open_folder)
        self.b_folder.pack(side="left", expand=True, fill="x", padx=(4, 0))

        self.colour = tk.StringVar(value="orange")
        self.mode = tk.StringVar(value="challenge")
        box = ttk.LabelFrame(side, text="Saha rengi", padding=6)
        box.pack(fill="x", pady=(8, 0))
        for k, t in COLOURS.items():
            ttk.Radiobutton(box, text=t, value=k, variable=self.colour).pack(anchor="w")
        box = ttk.LabelFrame(side, text="Mod", padding=6)
        box.pack(fill="x", pady=(6, 0))
        for k, t in MODES.items():
            ttk.Radiobutton(box, text=t, value=k, variable=self.mode).pack(anchor="w")

        row = ttk.Frame(side)
        row.pack(fill="x", pady=(8, 0))
        self.b_decide = ttk.Button(row, text="Yeniden karar", command=self.decide, state="disabled")
        self.b_decide.pack(side="left", expand=True, fill="x")
        self.b_replay = ttk.Button(row, text="Yavaş tekrar", command=self.replay, state="disabled")
        self.b_replay.pack(side="left", expand=True, fill="x", padx=(4, 0))

        self.clip = ttk.Label(side, text="Video seçilmedi", wraplength=280, foreground=DARK["dim"])
        self.clip.pack(fill="x", pady=(10, 4))
        self.verdict = tk.Label(side, text="—", font=("Segoe UI", 34, "bold"), fg="white", bg="#777",
                                width=10, height=1)
        self.verdict.pack(fill="x", pady=4)
        self.info = ttk.Label(side, text="", wraplength=280, justify="left")
        self.info.pack(fill="x", pady=4)

        box = ttk.LabelFrame(side, text="Hakem kararı", padding=6)
        box.pack(fill="x", pady=(8, 0))
        self.b_ok = ttk.Button(box, text="Sistemi onayla", command=lambda: self.final(None), state="disabled")
        self.b_ok.pack(fill="x")
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(4, 0))
        self.b_in = ttk.Button(row, text="IN ver", command=lambda: self.final("IN"), state="disabled")
        self.b_in.pack(side="left", expand=True, fill="x")
        self.b_out = ttk.Button(row, text="OUT ver", command=lambda: self.final("OUT"), state="disabled")
        self.b_out.pack(side="left", expand=True, fill="x", padx=(4, 0))
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(4, 0))
        self.b_noball = ttk.Button(row, text="Top yok", command=lambda: self.final("NO_BALL"), state="disabled")
        self.b_noball.pack(side="left", expand=True, fill="x")
        self.b_nocontact = ttk.Button(row, text="Temas yok", command=lambda: self.final("NO_CONTACT"), state="disabled")
        self.b_nocontact.pack(side="left", expand=True, fill="x", padx=(4, 0))
        row = ttk.Frame(side)
        row.pack(fill="x", pady=(8, 0))
        self.b_prev = ttk.Button(row, text="◀ Önceki klip", command=lambda: self.step_clip(-1), state="disabled")
        self.b_prev.pack(side="left", expand=True, fill="x")
        self.b_next = ttk.Button(row, text="Sonraki klip ▶", command=lambda: self.step_clip(1), state="disabled")
        self.b_next.pack(side="left", expand=True, fill="x", padx=(4, 0))
        self.status = ttk.Label(side, text="Hazır. Bir ralli klibi ya da maç videosu açın.", wraplength=280,
                                foreground=DARK["dim"])
        self.status.pack(fill="x", pady=(10, 0))

        # clip list under the picture
        lst = ttk.Frame(root, padding=(8, 0, 8, 8))
        lst.grid(row=2, column=0, sticky="nsew")
        head = ttk.Frame(lst)
        head.pack(fill="x")
        self.list_title = ttk.Label(head, text="Klipler")
        self.list_title.pack(side="left")
        self.b_batch = ttk.Button(head, text="Hepsine karar ver", command=self.batch, state="disabled")
        self.b_batch.pack(side="right")
        self.tree = ttk.Treeview(lst, columns=("dur", "dec"), height=6)
        self.tree.heading("#0", text="Klip")
        self.tree.heading("dur", text="Süre (s)")
        self.tree.heading("dec", text="Sistem kararı")
        self.tree.column("#0", width=600)
        self.tree.column("dur", width=90, anchor="center")
        self.tree.column("dec", width=230)
        bar = ttk.Scrollbar(lst, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=bar.set)
        self.tree.pack(side="left", fill="both", expand=True, pady=(4, 0))
        bar.pack(side="right", fill="y", pady=(4, 0))
        self.tree.bind("<<TreeviewSelect>>", self.pick_clip)

        self.show(np.zeros((VIEW_H, VIEW_W, 3), np.uint8))
        root.after(100, self.poll)

    # ---- background work: worker threads never touch Tk, they put messages in self.jobs -----------------
    def post(self, *msg):
        self.jobs.put(msg)

    def run_bg(self, fn, *args):
        def wrap():
            try:
                fn(*args)
            except Exception as e:  # shown to the user instead of a silent dead thread
                self.post("error", repr(e))
            self.post("idle")
        self.busy = True
        self.set_buttons()
        threading.Thread(target=wrap, daemon=True).start()

    def poll(self):
        while not self.jobs.empty():
            kind, *a = self.jobs.get()
            if kind == "status":
                self.status.configure(text=a[0])
            elif kind == "error":
                self.status.configure(text=f"Hata: {a[0]}")
            elif kind == "clips":
                self.set_clips(*a)
            elif kind == "row":
                # the list may have been replaced meanwhile; a referee decision stays visible
                if self.tree.exists(str(a[0])) and "(hakem)" not in self.tree.set(str(a[0]), "dec"):
                    self.tree.set(str(a[0]), "dec", a[1])
            elif kind == "result":
                if a[0] == self.path:
                    self.result(*a)
            elif kind == "idle":
                self.busy = False
                self.set_buttons()
        self.root.after(100, self.poll)

    def analyse(self, path, mode, colour):
        """Decision of one clip, cached; runs in a worker thread."""
        key = (path, mode, colour)
        if key not in self.results:
            if self.model is None:
                from ultralytics import YOLO
                self.model = YOLO(str(rf.WEIGHTS))
            self.results[key], self.dets[path] = rf.analyse(path, colour, mode, self.model, self.dets.get(path))
        return self.results[key]

    # ---- input --------------------------------------------------------------------------------------
    def open_video(self, path=None):
        path = path or filedialog.askopenfilename(
            initialdir=ROOT / "data", filetypes=[("Video", " ".join(f"*{e}" for e in VIDEO_EXT)), ("Hepsi", "*.*")])
        if not path:
            return
        path = Path(path)
        _, _, dur = video_info(path)
        if dur > LONG_S and messagebox.askyesno(
                "Maç videosu", f"{path.name} {dur / 60:.1f} dakika: bir ralli klibi değil, maç videosu gibi "
                f"görünüyor.\n\nAna kamera bölümleri ralli kliplerine kırpılsın mı?\n"
                f"(Klipler data/clips/{path.stem}/ klasörüne yazılır; uzun videolarda birkaç dakika sürer.)"):
            self.run_bg(self.cut, path)
            return
        self.set_clips([path], None, path.parent.name)
        self.tree.selection_set(str(path))  # decides it (pick_clip)

    def open_folder(self, folder=None):
        folder = folder or filedialog.askdirectory(initialdir=ROOT / "data" / "clips")
        if not folder:
            return
        clips = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in VIDEO_EXT)
        if not clips:
            self.status.configure(text="Bu klasörde video yok.")
            return
        self.run_bg(self.load_clips, clips, Path(folder).name)

    def cut(self, path):
        out = cutter.process(path, ROOT / "data" / "clips", log=lambda t: self.post("status", f"Kırpılıyor: {t}"))
        clips = sorted(out.glob("*.mp4")) if out else []
        if not clips:
            self.post("status", "Ana kamera bölümü bulunamadı, klip çıkmadı.")
            return
        self.load_clips(clips, out.name)

    def load_clips(self, clips, name):
        self.post("status", "Saha rengi tahmin ediliyor…")
        colour, found = guess_colour(clips)
        self.post("clips", clips, colour, name, found)

    def set_clips(self, clips, colour, name, found=None):
        self.clips = clips
        self.tree.delete(*self.tree.get_children())
        marks = {}  # earlier referee decisions, the last one per clip counts
        if LOG.exists():
            with open(LOG, newline="", encoding="utf-8") as fh:
                marks = {r["clip"]: f"{MARK.get(r['referee'], r['referee'])}  (hakem)" for r in csv.DictReader(fh)}
        for p in clips:
            self.tree.insert("", "end", iid=str(p), text=p.name,
                             values=(f"{video_info(p)[2]:.1f}", marks.get(p.name, "")))
        self.list_title.configure(text=f"Klipler: {name} ({len(clips)})")
        if found is not None:
            tried = ", ".join(f"{COLOURS[c].lower()} {v}" for c, v in found.items())
            if colour:
                self.colour.set(colour)
                self.status.configure(text=f"{len(clips)} klip. Saha rengi: {COLOURS[colour].lower()} "
                                           f"(saha bulunan örnek kare: {tried}). Bir klip seçin.")
            else:
                self.status.configure(text=f"{len(clips)} klip. Uyarı: saha hiçbir renkte bulunamadı ({tried}); "
                                           f"bu saha rengi sistemde tanımlı değil, kararlar 'KARAR YOK' çıkar.")
        self.set_buttons()

    # ---- decision -----------------------------------------------------------------------------------
    def pick_clip(self, _event=None):
        sel = self.tree.selection()
        if sel and not self.busy and Path(sel[0]) != self.path:
            self.load(Path(sel[0]))

    def neighbour(self, step):
        """The clip before (-1) / after (1) the open one in the list, None at the ends; no open clip: the first."""
        i = self.clips.index(self.path) + step if self.path in self.clips else min(step, 0)
        return self.clips[i] if 0 <= i < len(self.clips) else None

    def step_clip(self, step):
        path = self.neighbour(step)
        self.tree.selection_set(str(path))
        self.tree.see(str(path))
        self.load(path)

    def load(self, path):
        self.stop()
        self.path, self.res = path, None
        self.clip.configure(text=path.name)
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(path))
        self.frames, self.fps, _ = video_info(path)
        self.bar.configure(to=max(self.frames - 1, 1))
        self.seek(0)
        self.decide()

    def decide(self):
        if self.path is None or self.busy:
            return
        self.stop()
        self.res = None
        self.verdict.configure(text="…", bg="#777")
        self.info.configure(text="")
        self.status.configure(text="İşleniyor: top tespiti, yörünge, saha, karar…")
        path, mode, colour = self.path, self.mode.get(), self.colour.get()

        def job():
            res = self.analyse(path, mode, colour)
            self.post("row", path, f"{TEXT[res['decision']]}  ({SHORT[mode]})")
            self.post("result", path, mode, colour, res)
        self.run_bg(job)

    def batch(self):
        mode, colour, clips = self.mode.get(), self.colour.get(), list(self.clips)
        if not messagebox.askyesno("Hepsine karar ver", f"Sistem {len(clips)} klibin hepsine karar verecek. Bu "
                                   "birkaç dakika sürebilir.\n\nEmin misiniz?", default="no"):
            return

        def job():
            rows = []
            for i, p in enumerate(clips, 1):
                self.post("status", f"Hepsine karar: {i}/{len(clips)} {p.name}")
                res = self.analyse(p, mode, colour)
                self.post("row", p, f"{TEXT[res['decision']]}  ({SHORT[mode]})")
                fps = self.dets[p][3]
                rows.append([p.name, mode, colour, res["decision"],
                             None if res["frame"] is None else round(res["frame"] / fps, 2),
                             None if res["d_rule"] is None else round(res["d_rule"], 1),
                             None if res["band"] is None else round(res["band"], 1)])
            out = ROOT / "runs" / "panel" / f"batch_{clips[0].parent.name}_{mode}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["clip", "mode", "court_colour", "system", "contact_s", "d_rule", "band"])
                w.writerows(rows)
            count = {t: sum(r[3] == t for r in rows) for t in ("IN", "OUT", "BELIRSIZ")}
            self.post("status", f"{len(rows)} klip: IN {count['IN']}, OUT {count['OUT']}, BELİRSİZ "
                                f"{count['BELIRSIZ']}, karar yok {len(rows) - sum(count.values())}. "
                                f"Tablo: runs/panel/{out.name}")
        self.run_bg(job)

    def result(self, path, mode, colour, res):
        self.res, self.res_mode, self.res_colour = res, mode, colour
        _, n, _, fps = self.dets[path]
        d = res["decision"]
        self.verdict.configure(text=TEXT[d], bg=BG.get(d, "#777"))
        lines = []
        if d in WHY:
            lines.append(WHY[d])
        if res["frame"] is not None:
            lines.append(f"Temas anı: {res['frame'] / fps:.2f} s (kare {res['frame']})".replace(".", ","))
        if res["d_rule"] is not None:
            side = "içeride" if res["d_rule"] > 0 else "dışarıda"
            lines.append(f"Top çizginin {abs(res['d_rule']):.1f} px {side} (360p, top yarıçapı dahil)")
            lines.append(f"Belirsizlik bandı: ±{res['band']:.1f} px")
        if n < rf.tr.END_WIN[1] * fps:
            lines.append(f"Uyarı: klip {rf.tr.END_WIN[1]:.1f} s'den kısa; ralli sonu mu?")
        self.info.configure(text="\n".join(lines))
        self.status.configure(text=f"{MODES[mode]}, {COLOURS[colour].lower()} saha. Hakem kararını bekliyor.")
        self.set_buttons()
        self.show_contact()

    def final(self, given):
        d = self.res["decision"]
        referee = given or d
        self.stop()
        LOG.parent.mkdir(parents=True, exist_ok=True)
        new = not LOG.exists()
        with open(LOG, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["time", "clip", "mode", "court_colour", "system", "frame", "d_rule", "band", "referee"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), self.path.name, self.res_mode, self.res_colour,
                        d, self.res["frame"], None if self.res["d_rule"] is None else round(self.res["d_rule"], 1),
                        None if self.res["band"] is None else round(self.res["band"], 1), referee])
        how = "sistem onaylandı" if given is None else ("sistemle aynı" if given == d else "sistem değiştirildi")
        referee_text = MARK.get(referee, referee)
        if self.tree.exists(str(self.path)):
            self.tree.set(str(self.path), "dec", f"{referee_text}  (hakem)")
        self.verdict.configure(text=referee_text, bg=BG[referee])
        self.status.configure(text=f"Hakem kararı: {referee_text} ({how}). Kaydedildi: runs/panel/decisions.csv")
        for b in (self.b_ok, self.b_in, self.b_out, self.b_noball, self.b_nocontact):
            b.configure(state="disabled")

    # ---- display ------------------------------------------------------------------------------------
    def show(self, bgr):
        h, w = bgr.shape[:2]
        s = min(VIEW_W / w, VIEW_H / h)
        img = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.view.configure(image=self.photo, width=VIEW_W, height=VIEW_H)

    def contact_image(self):
        raw = rf.reader(self.path)(self.res["frame"])
        img = rf.draw(raw.copy(), self.res)
        if self.res["point"] is not None and not np.isnan(self.res["point"][1]):
            if self.res["court"] is not None:  # the zoom shows the bare ball and only the court boundary
                cv2.polylines(raw, [np.int32(self.res["court"]["polygon"])], True, (0, 200, 0), 1)
            img = zoom_inset(img, raw, self.res["point"], self.res["scale"])
        return img

    def show_contact(self):
        if self.res is not None and self.res["frame"] is not None:
            self.position(self.res["frame"])
            self.show(self.contact_image())

    def stop(self):
        if self.playing:
            self.root.after_cancel(self.playing)
            self.playing = None
            self.b_play.configure(text="▶ Oynat")

    def position(self, k):
        """Move the bar and the time label to frame k."""
        self.frame_no = k
        self.bar.set(k)
        self.time.configure(text=f"{k / self.fps:.1f} / {self.frames / self.fps:.1f} s".replace(".", ","))

    def seek(self, k):
        if self.cap is None:
            return
        self.stop()
        k = min(max(int(k), 0), max(self.frames - 1, 0))
        self.position(k)
        if self.res is not None and k == self.res["frame"]:
            self.show(self.contact_image())
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = self.cap.read()
        if ok:
            self.show(f)

    def drag(self, event):
        self.seek(round(event.x / max(self.bar.winfo_width(), 1) * (self.frames - 1)))
        return "break"

    def play(self, start, end, speed, overlay=None, done=None):
        """Play frames start..end (incl.) at speed x real time; overlay(img, k) draws on each frame."""
        self.stop()
        cap = cv2.VideoCapture(str(self.path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        delay = max(int(1000 / fps / speed), 1)

        def step(k):
            ok, f = cap.read()
            if not ok or k > end:
                cap.release()
                self.playing = None
                self.b_play.configure(text="▶ Oynat")
                if done:
                    done()
                return
            self.position(k)
            self.show(overlay(f, k) if overlay else f)
            self.playing = self.root.after(delay, step, k + 1)
        self.b_play.configure(text="⏸ Durdur")
        step(start)

    def play_all(self):
        """Play / pause from the current position."""
        if self.playing:
            self.stop()
            return
        start = 0 if self.frame_no >= self.frames - 1 else self.frame_no
        self.play(start, self.frames - 1, 1.0)

    def replay(self):
        k, fps = self.res["frame"], self.dets[self.path][3]
        x, y = self.res["track"]
        s = self.res["scale"]

        def trail(img, f):
            t = max(2, round(2 / s))
            pts = [(int(x[i] / s), int(y[i] / s)) for i in range(max(f - 30, 0), f + 1) if not np.isnan(y[i])]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(img, a, b, (0, 255, 255), t)
            if f == k:
                cv2.putText(img, "TEMAS", (int(img.shape[0] / 36), int(img.shape[0] * 0.95)),
                            cv2.FONT_HERSHEY_SIMPLEX, img.shape[0] / 300, (0, 0, 255), t * 2, cv2.LINE_AA)
            return img
        self.play(max(k - int(REPLAY_S * fps), 0), k, REPLAY_SPEED, trail, done=self.show_contact)

    def set_buttons(self):
        idle = not self.busy
        has = idle and self.res is not None
        for b, on in ((self.b_video, idle), (self.b_folder, idle), (self.b_batch, idle and len(self.clips) > 0),
                      (self.b_decide, idle and self.path is not None), (self.b_play, self.path is not None),
                      (self.b_back, self.path is not None), (self.b_fwd, self.path is not None),
                      (self.b_prev, idle and self.neighbour(-1) is not None),
                      (self.b_next, idle and self.neighbour(1) is not None),
                      (self.b_noball, has), (self.b_nocontact, has),
                      (self.b_replay, has and self.res["frame"] is not None),
                      (self.b_ok, has and self.res["decision"] in ("IN", "OUT")), (self.b_in, has), (self.b_out, has)):
            b.configure(state="normal" if on else "disabled")


def main():
    root = tk.Tk()
    panel = Panel(root)
    if len(sys.argv) > 1:
        arg = Path(sys.argv[1])
        root.after(200, panel.open_folder if arg.is_dir() else panel.open_video, arg)
    root.mainloop()


if __name__ == "__main__":
    main()
