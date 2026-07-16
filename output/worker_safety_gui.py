"""
Worker Safety Detection System
Modern GUI Frontend — requires: ttkbootstrap, ultralytics, opencv-python, Pillow
Install: pip install ttkbootstrap ultralytics opencv-python pillow
"""

import tkinter as tk
from tkinter import filedialog
import ttkbootstrap as tbs
from ttkbootstrap.constants import *
import cv2
import threading
import os
import time
from PIL import Image, ImageTk
from ultralytics import YOLO

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH        = r'C:\Users\waqas\Desktop\worker_safety_project\models\best.pt'
OUTPUT_DIR        = r'C:\Users\waqas\Desktop\worker_safety_project\output'
VIOLATION_CLASSES = {'NO-Hardhat', 'NO-Safety Vest', 'NO-Mask'}
ACCENT       = "#00e5ff"
DANGER       = "#ff3b3b"
SUCCESS      = "#00e676"
BG_DARK      = "#0a0e1a"
BG_CARD      = "#111827"
BG_SURFACE   = "#1a2235"
TEXT_PRIMARY = "#e8f0fe"
TEXT_MUTED   = "#7a8ba8"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── YOLO loader ───────────────────────────────────────────────────────────────
model = None

def load_model_thread(callback):
    global model
    model = YOLO(MODEL_PATH)
    callback()


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ═════════════════════════════════════════════════════════════════════════════

class WorkerSafetyApp(tbs.Window):
    def __init__(self):
        super().__init__(themename="darkly")
        self.title("Worker Safety Detection System")
        self.geometry("1280x800")
        self.minsize(1100, 700)
        self.configure(bg=BG_DARK)

        # State
        self.cam_running      = False
        self.cam_thread       = None
        self.cap              = None
        self.image_paths      = []        # original selected paths
        self.annotated_images = []        # list of RGB numpy arrays (one per image)
        self.img_index        = 0
        self.model_ready      = False
        self.stats            = {"safe": 0, "violation": 0, "processed": 0}

        self._build_ui()
        self._start_model_load()

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self._build_sidebar()
        self._build_main()

    def _build_sidebar(self):
        sb = tk.Frame(self, bg=BG_CARD, width=240)
        sb.grid(row=0, column=0, sticky="nsew")
        sb.grid_propagate(False)
        sb.columnconfigure(0, weight=1)

        logo_frame = tk.Frame(sb, bg=BG_CARD, pady=28)
        logo_frame.grid(row=0, column=0, sticky="ew")
        tk.Label(logo_frame, text="⚠", font=("Courier New", 28), fg=ACCENT, bg=BG_CARD).pack()
        tk.Label(logo_frame, text="SAFETY\nDETECTOR", font=("Courier New", 13, "bold"),
                 fg=TEXT_PRIMARY, bg=BG_CARD, justify="center").pack()
        tk.Label(logo_frame, text="v2.0  ·  YOLOv8", font=("Courier New", 8),
                 fg=TEXT_MUTED, bg=BG_CARD).pack(pady=(4, 0))

        tk.Frame(sb, bg=ACCENT, height=1).grid(row=1, column=0, sticky="ew", padx=20)

        nav = tk.Frame(sb, bg=BG_CARD, pady=20)
        nav.grid(row=2, column=0, sticky="ew")
        self.btn_camera = self._nav_btn(nav, "📷  Live Camera", self._switch_camera)
        self.btn_image  = self._nav_btn(nav, "🖼  Image Upload", self._switch_image)
        self.btn_camera.pack(fill="x", padx=16, pady=5)
        self.btn_image.pack(fill="x", padx=16, pady=5)

        tk.Frame(sb, bg=ACCENT, height=1).grid(row=3, column=0, sticky="ew", padx=20, pady=(10,0))
        tk.Label(sb, text="SESSION STATS", font=("Courier New", 9, "bold"),
                 fg=TEXT_MUTED, bg=BG_CARD, pady=10).grid(row=4, column=0)

        stats_frame = tk.Frame(sb, bg=BG_CARD)
        stats_frame.grid(row=5, column=0, sticky="ew", padx=16)
        stats_frame.columnconfigure(0, weight=1)
        stats_frame.columnconfigure(1, weight=1)
        self.lbl_processed = self._stat_box(stats_frame, "IMAGES",  "0", ACCENT,   0, 0)
        self.lbl_safe      = self._stat_box(stats_frame, "SAFE",    "0", SUCCESS,  0, 1)
        self.lbl_violation = self._stat_box(stats_frame, "ALERTS",  "0", DANGER,   1, 0)

        tk.Frame(sb, bg=BG_SURFACE, height=1).grid(row=6, column=0, sticky="ew", padx=20, pady=(20,0))
        self.model_status = tk.Label(sb, text="⏳ Loading model...",
                                     font=("Courier New", 9), fg="#ffb300",
                                     bg=BG_CARD, pady=12)
        self.model_status.grid(row=7, column=0)

        tk.Frame(sb, bg=BG_CARD).grid(row=8, column=0, sticky="ns")
        sb.rowconfigure(8, weight=1)
        tk.Button(sb, text="✕  QUIT", font=("Courier New", 10, "bold"),
                  fg=DANGER, bg=BG_CARD, bd=0, activeforeground="#fff",
                  activebackground=DANGER, cursor="hand2",
                  command=self._quit, pady=14).grid(row=9, column=0, sticky="ew")

    def _nav_btn(self, parent, text, cmd):
        return tk.Button(parent, text=text, font=("Courier New", 10, "bold"),
                         fg=TEXT_PRIMARY, bg=BG_SURFACE, bd=0, pady=12,
                         activeforeground=BG_DARK, activebackground=ACCENT,
                         cursor="hand2", command=cmd, anchor="w", padx=14)

    def _stat_box(self, parent, label, value, color, row, col):
        frame = tk.Frame(parent, bg=BG_SURFACE, padx=10, pady=8)
        frame.grid(row=row, column=col, padx=4, pady=4, sticky="ew")
        tk.Label(frame, text=label, font=("Courier New", 7), fg=TEXT_MUTED, bg=BG_SURFACE).pack()
        lbl = tk.Label(frame, text=value, font=("Courier New", 18, "bold"), fg=color, bg=BG_SURFACE)
        lbl.pack()
        return lbl

    def _build_main(self):
        main = tk.Frame(self, bg=BG_DARK)
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)

        topbar = tk.Frame(main, bg=BG_CARD, height=56)
        topbar.grid(row=0, column=0, sticky="ew")
        topbar.columnconfigure(1, weight=1)
        self.mode_label = tk.Label(topbar, text="  SELECT A MODE",
                                   font=("Courier New", 14, "bold"),
                                   fg=ACCENT, bg=BG_CARD, padx=20, pady=16)
        self.mode_label.grid(row=0, column=0)
        self.status_dot = tk.Label(topbar, text="●  IDLE",
                                   font=("Courier New", 10), fg=TEXT_MUTED,
                                   bg=BG_CARD, padx=20)
        self.status_dot.grid(row=0, column=2)

        self.notebook = tk.Frame(main, bg=BG_DARK)
        self.notebook.grid(row=1, column=0, sticky="nsew")
        self.notebook.columnconfigure(0, weight=1)
        self.notebook.rowconfigure(0, weight=1)

        self.splash_frame = self._build_splash(self.notebook)
        self.camera_frame = self._build_camera_panel(self.notebook)
        self.image_frame  = self._build_image_panel(self.notebook)
        self.splash_frame.grid(row=0, column=0, sticky="nsew")

    def _build_splash(self, parent):
        f = tk.Frame(parent, bg=BG_DARK)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)
        inner = tk.Frame(f, bg=BG_DARK)
        inner.place(relx=0.5, rely=0.5, anchor="center")
        tk.Label(inner, text="⚠", font=("Courier New", 64), fg=ACCENT, bg=BG_DARK).pack()
        tk.Label(inner, text="WORKER SAFETY DETECTION",
                 font=("Courier New", 22, "bold"), fg=TEXT_PRIMARY, bg=BG_DARK).pack(pady=(8,0))
        tk.Label(inner, text="Real-time PPE violation detection powered by YOLOv8",
                 font=("Courier New", 11), fg=TEXT_MUTED, bg=BG_DARK).pack(pady=(4, 32))
        btn_row = tk.Frame(inner, bg=BG_DARK)
        btn_row.pack()
        self._big_btn(btn_row, "📷  LIVE CAMERA",   ACCENT,   self._switch_camera).pack(side="left", padx=12)
        self._big_btn(btn_row, "🖼  UPLOAD IMAGES", SUCCESS,  self._switch_image).pack(side="left",  padx=12)
        return f

    def _big_btn(self, parent, text, color, cmd):
        return tk.Button(parent, text=text, font=("Courier New", 12, "bold"),
                         fg=BG_DARK, bg=color, bd=0, padx=28, pady=16,
                         activeforeground=BG_DARK, activebackground="#ffffff",
                         cursor="hand2", command=cmd)

    def _build_camera_panel(self, parent):
        f = tk.Frame(parent, bg=BG_DARK)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)
        self.cam_canvas = tk.Canvas(f, bg="#000", highlightthickness=0)
        self.cam_canvas.grid(row=0, column=0, sticky="nsew", padx=16, pady=(16,8))
        ctrl = tk.Frame(f, bg=BG_DARK, pady=8)
        ctrl.grid(row=1, column=0, sticky="ew", padx=16)
        self.btn_start_cam = tk.Button(ctrl, text="▶  START",
                                       font=("Courier New", 11, "bold"),
                                       fg=BG_DARK, bg=SUCCESS, bd=0, padx=24, pady=10,
                                       cursor="hand2", command=self._toggle_camera)
        self.btn_start_cam.pack(side="left", padx=(0,10))
        self.cam_info = tk.Label(ctrl, text="Camera: Stopped",
                                 font=("Courier New", 10), fg=TEXT_MUTED, bg=BG_DARK)
        self.cam_info.pack(side="left", padx=10)
        self.violation_banner = tk.Label(ctrl, text="",
                                         font=("Courier New", 12, "bold"), fg=DANGER, bg=BG_DARK)
        self.violation_banner.pack(side="right", padx=10)
        return f

    def _build_image_panel(self, parent):
        f = tk.Frame(parent, bg=BG_DARK)
        f.columnconfigure(0, weight=3)
        f.columnconfigure(1, weight=1)
        f.rowconfigure(1, weight=1)

        # ── Top toolbar ──
        ctrl = tk.Frame(f, bg=BG_CARD, pady=10)
        ctrl.grid(row=0, column=0, columnspan=2, sticky="ew")

        tk.Button(ctrl, text="📂  SELECT IMAGES",
                  font=("Courier New", 10, "bold"),
                  fg=BG_DARK, bg=ACCENT, bd=0, padx=20, pady=8,
                  cursor="hand2", command=self._select_images).pack(side="left", padx=16)

        tk.Button(ctrl, text="⚙  RUN DETECTION",
                  font=("Courier New", 10, "bold"),
                  fg=BG_DARK, bg=SUCCESS, bd=0, padx=20, pady=8,
                  cursor="hand2", command=self._run_image_detection).pack(side="left", padx=8)

        tk.Button(ctrl, text="📁  OPEN OUTPUT",
                  font=("Courier New", 10, "bold"),
                  fg=TEXT_PRIMARY, bg=BG_SURFACE, bd=0, padx=20, pady=8,
                  cursor="hand2", command=lambda: os.startfile(OUTPUT_DIR)).pack(side="left", padx=8)

        self.img_count_lbl = tk.Label(ctrl, text="No images selected",
                                      font=("Courier New", 9), fg=TEXT_MUTED, bg=BG_CARD)
        self.img_count_lbl.pack(side="right", padx=20)

        # ── Image canvas ──
        self.img_canvas = tk.Canvas(f, bg="#0a0e1a", highlightthickness=0)
        self.img_canvas.grid(row=1, column=0, sticky="nsew", padx=(16,8), pady=16)

        # ── Results panel ──
        rp = tk.Frame(f, bg=BG_CARD)
        rp.grid(row=1, column=1, sticky="nsew", padx=(0,16), pady=16)
        rp.columnconfigure(0, weight=1)
        rp.rowconfigure(1, weight=1)
        tk.Label(rp, text="RESULTS LOG", font=("Courier New", 10, "bold"),
                 fg=ACCENT, bg=BG_CARD, pady=12).grid(row=0, column=0, sticky="ew")
        self.results_text = tk.Text(rp, bg=BG_DARK, fg=TEXT_PRIMARY,
                                    font=("Courier New", 9), bd=0,
                                    wrap="word", state="disabled",
                                    insertbackground=ACCENT, padx=10, pady=8)
        self.results_text.grid(row=1, column=0, sticky="nsew")

        # ── Navigation bar ──
        nav = tk.Frame(f, bg=BG_SURFACE, pady=8)
        nav.grid(row=2, column=0, columnspan=2, sticky="ew", padx=16, pady=(0,8))

        self.btn_prev = tk.Button(nav, text="◀  PREV",
                                  font=("Courier New", 10, "bold"),
                                  fg=TEXT_PRIMARY, bg=BG_CARD, bd=0,
                                  padx=20, pady=8, cursor="hand2",
                                  command=self._prev_image)
        self.btn_prev.pack(side="left", padx=(8, 4))

        self.btn_next = tk.Button(nav, text="NEXT  ▶",
                                  font=("Courier New", 10, "bold"),
                                  fg=TEXT_PRIMARY, bg=BG_CARD, bd=0,
                                  padx=20, pady=8, cursor="hand2",
                                  command=self._next_image)
        self.btn_next.pack(side="left", padx=4)

        # Thumbnail strip — small clickable previews
        self.thumb_frame = tk.Frame(nav, bg=BG_SURFACE)
        self.thumb_frame.pack(side="left", padx=16, fill="x", expand=True)

        self.img_nav_label = tk.Label(nav, text="No results yet",
                                      font=("Courier New", 10), fg=TEXT_MUTED, bg=BG_SURFACE)
        self.img_nav_label.pack(side="right", padx=12)

        return f

    # ── Model Loading ─────────────────────────────────────────────────────────

    def _start_model_load(self):
        threading.Thread(target=load_model_thread,
                         args=(self._on_model_ready,), daemon=True).start()

    def _on_model_ready(self):
        self.model_ready = True
        self.model_status.config(text="✅ Model ready", fg=SUCCESS)

    # ── Mode Switching ────────────────────────────────────────────────────────

    def _switch_camera(self):
        self._stop_camera()
        self.splash_frame.grid_remove()
        self.image_frame.grid_remove()
        self.camera_frame.grid(row=0, column=0, sticky="nsew")
        self.mode_label.config(text="  📷  LIVE CAMERA")
        self._set_nav_active(self.btn_camera)

    def _switch_image(self):
        self._stop_camera()
        self.splash_frame.grid_remove()
        self.camera_frame.grid_remove()
        self.image_frame.grid(row=0, column=0, sticky="nsew")
        self.mode_label.config(text="  🖼  IMAGE UPLOAD")
        self._set_nav_active(self.btn_image)

    def _set_nav_active(self, active_btn):
        for btn in [self.btn_camera, self.btn_image]:
            btn.config(bg=BG_SURFACE, fg=TEXT_PRIMARY)
        active_btn.config(bg=ACCENT, fg=BG_DARK)

    # ── Camera Logic ──────────────────────────────────────────────────────────

    def _toggle_camera(self):
        if self.cam_running:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        if not self.model_ready:
            self._log("⏳ Model still loading, please wait..."); return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self._log("❌ Could not open webcam."); return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cam_running = True
        self.btn_start_cam.config(text="■  STOP", bg=DANGER)
        self.status_dot.config(text="●  LIVE", fg=DANGER)
        self.cam_info.config(text="Camera: Running")
        self.cam_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.cam_thread.start()

    def _stop_camera(self):
        self.cam_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.btn_start_cam.config(text="▶  START", bg=SUCCESS)
        self.status_dot.config(text="●  IDLE", fg=TEXT_MUTED)
        self.cam_info.config(text="Camera: Stopped")
        self.violation_banner.config(text="")

    def _camera_loop(self):
        while self.cam_running:
            ret, frame = self.cap.read()
            if not ret:
                break
            results = model.predict(frame, conf=0.5, verbose=False)
            annotated, detected, violations = self._annotate_full_res(frame.copy(), results)
            self.stats["processed"] += 1
            if violations:
                self.stats["violation"] += 1
            else:
                self.stats["safe"] += 1
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            self.after(0, self._display_on_canvas, rgb, self.cam_canvas)
            self.after(0, self._update_cam_ui, violations)
            time.sleep(0.03)

    def _update_cam_ui(self, violations):
        if violations:
            self.violation_banner.config(
                text=f"🚨  VIOLATION: {', '.join(set(violations))}", fg=DANGER)
        else:
            self.violation_banner.config(text="✅  ALL SAFE", fg=SUCCESS)
        self.lbl_processed.config(text=str(self.stats["processed"]))
        self.lbl_safe.config(text=str(self.stats["safe"]))
        self.lbl_violation.config(text=str(self.stats["violation"]))

    # ── Image Logic ───────────────────────────────────────────────────────────

    def _select_images(self):
        paths = filedialog.askopenfilenames(
            title="Select images",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"), ("All", "*.*")]
        )
        if paths:
            self.image_paths      = list(paths)
            self.annotated_images = []
            self.img_index        = 0
            self.img_count_lbl.config(text=f"{len(self.image_paths)} image(s) selected")
            self._log(f"📂 {len(self.image_paths)} image(s) loaded. Press RUN DETECTION.\n")
            # Clear old thumbnails
            for w in self.thumb_frame.winfo_children():
                w.destroy()
            self.img_nav_label.config(text="Ready — click Run Detection")

    def _run_image_detection(self):
        if not self.model_ready:
            self._log("⏳ Model still loading..."); return
        if not self.image_paths:
            self._log("⚠️  No images selected."); return
        # Reset state for fresh run
        self.annotated_images = []
        self.img_index = 0
        for w in self.thumb_frame.winfo_children():
            w.destroy()
        threading.Thread(target=self._image_detection_thread, daemon=True).start()

    def _image_detection_thread(self):
        self.after(0, lambda: self.status_dot.config(text="●  PROCESSING", fg="#ffb300"))
        self._log("─" * 40)
        self._log("  RUNNING DETECTION\n")

        for i, path in enumerate(self.image_paths):
            frame = cv2.imread(path)
            if frame is None:
                self._log(f"  ⚠️  Skipped (unreadable): {os.path.basename(path)}\n")
                continue

            # Upscale tiny images so text is always readable
            orig_h, orig_w = frame.shape[:2]
            if max(orig_w, orig_h) < 1280:
                scale_up = 1280 / max(orig_w, orig_h)
                frame = cv2.resize(frame,
                                   (int(orig_w * scale_up), int(orig_h * scale_up)),
                                   interpolation=cv2.INTER_LINEAR)

            results = model.predict(frame, conf=0.5, verbose=False)
            annotated, detected, violations = self._annotate_full_res(frame.copy(), results)

            # ── Save with unique name: originalname_N_detected.ext ──────────
            name, ext = os.path.splitext(os.path.basename(path))
            save_name = f"{name}_{i+1:03d}_detected{ext}"
            save_path = os.path.join(OUTPUT_DIR, save_name)
            cv2.imwrite(save_path, annotated)

            # Store RGB for preview navigation
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            self.annotated_images.append(rgb)

            # Stats
            self.stats["processed"] += 1
            if violations:
                self.stats["violation"] += 1
                status_str = f"🚨 VIOLATION: {', '.join(sorted(set(violations)))}"
            else:
                self.stats["safe"] += 1
                status_str = "✅ SAFE"

            self._log(f"  [{i+1}/{len(self.image_paths)}] {os.path.basename(path)}")
            self._log(f"      Status : {status_str}")
            if detected:
                self._log(f"      Found  : {', '.join(detected)}")
            self._log(f"      Saved  : {save_name}\n")

            # Add thumbnail to nav bar and show first image
            idx_snapshot = len(self.annotated_images) - 1
            self.after(0, self._add_thumbnail, rgb, idx_snapshot)
            if idx_snapshot == 0:
                self.after(0, self._refresh_image_canvas)
            self.after(0, self._update_stats_labels)

        self._log("─" * 40)
        self._log(f"  ✅ Done! {len(self.annotated_images)} image(s) processed.")
        self._log(f"  Saved to: {OUTPUT_DIR}\n")
        self.after(0, lambda: self.status_dot.config(text="●  DONE", fg=SUCCESS))
        self.after(0, self._refresh_image_canvas)

    # ── Annotation ────────────────────────────────────────────────────────────

    def _annotate_full_res(self, frame, results):
        detected   = [model.names[int(c)] for c in results[0].boxes.cls]
        violations = [d for d in detected if d in VIOLATION_CLASSES]
        confs      = results[0].boxes.conf.tolist()
        h, w       = frame.shape[:2]
        scale      = max(w, h) / 1000.0
        font       = cv2.FONT_HERSHEY_DUPLEX
        thickness  = max(2, int(3 * scale))
        fs_box     = max(0.7, 0.9 * scale)
        fs_banner  = max(1.2, 1.6 * scale)

        for box, cls_id, conf in zip(results[0].boxes.xyxy.tolist(),
                                     results[0].boxes.cls.tolist(), confs):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls_id)]
            color = (0, 0, 220) if label in VIOLATION_CLASSES else (0, 200, 80)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness + 1)
            txt = f"{label}  {conf:.0%}"
            (tw, th), bl = cv2.getTextSize(txt, font, fs_box, thickness)
            lbl_y = max(y1 - 10, th + 10)
            cv2.rectangle(frame, (x1, lbl_y - th - bl - 6), (x1 + tw + 10, lbl_y + bl), color, -1)
            cv2.putText(frame, txt, (x1 + 5, lbl_y - bl), font, fs_box, (255,255,255), thickness)

        banner_h = max(70, int(80 * scale))
        if violations:
            bc   = (0, 0, 180)
            btxt = f"VIOLATION DETECTED: {', '.join(sorted(set(violations)))}"
        else:
            bc   = (0, 160, 60)
            btxt = "ALL WORKERS COMPLIANT — NO VIOLATIONS"

        cv2.rectangle(frame, (0, 0), (w, banner_h), bc, -1)
        (btw, bth), _ = cv2.getTextSize(btxt, font, fs_banner, thickness + 1)
        bx = max(16, (w - btw) // 2)
        by = banner_h // 2 + bth // 2
        cv2.putText(frame, btxt, (bx, by), font, fs_banner, (255,255,255), thickness + 1)

        bar_h = max(50, int(55 * scale))
        cv2.rectangle(frame, (0, h - bar_h), (w, h), (20, 20, 20), -1)
        info = f"Detected: {', '.join(detected) if detected else 'None'}    |    Conf: 0.50"
        cv2.putText(frame, info, (16, h - max(14, int(16 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.55, 0.65 * scale),
                    (180,180,180), max(1, thickness - 1))

        return frame, detected, violations

    # ── Canvas Display ────────────────────────────────────────────────────────

    def _display_on_canvas(self, rgb_array, canvas):
        """Fit rgb_array onto canvas preserving aspect ratio."""
        canvas.update_idletasks()
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 10 or ch < 10:
            # Canvas not laid out yet — retry shortly
            canvas.after(80, lambda: self._display_on_canvas(rgb_array, canvas))
            return
        img = Image.fromarray(rgb_array)
        iw, ih = img.size
        ratio  = min(cw / iw, ch / ih)
        img    = img.resize((max(1, int(iw * ratio)), max(1, int(ih * ratio))), Image.LANCZOS)
        photo  = ImageTk.PhotoImage(img)
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, anchor="center", image=photo)
        canvas._photo = photo   # keep reference — prevents garbage collection

    def _refresh_image_canvas(self):
        """Show the currently selected image and update the nav label."""
        if not self.annotated_images:
            self.img_nav_label.config(text="No results yet")
            return
        idx   = self.img_index
        total = len(self.annotated_images)
        fname = os.path.basename(self.image_paths[idx]) if idx < len(self.image_paths) else ""
        self.img_nav_label.config(text=f"  {idx+1} / {total}  —  {fname}")
        self._display_on_canvas(self.annotated_images[idx], self.img_canvas)
        self._highlight_thumbnail(idx)

    def _prev_image(self):
        if not self.annotated_images:
            self._log("⚠️  Run detection first."); return
        self.img_index = (self.img_index - 1) % len(self.annotated_images)
        self._refresh_image_canvas()

    def _next_image(self):
        if not self.annotated_images:
            self._log("⚠️  Run detection first."); return
        self.img_index = (self.img_index + 1) % len(self.annotated_images)
        self._refresh_image_canvas()

    # ── Thumbnails ────────────────────────────────────────────────────────────

    def _add_thumbnail(self, rgb_array, idx):
        """Add a small clickable thumbnail to the nav bar for image at idx."""
        img   = Image.fromarray(rgb_array)
        img.thumbnail((60, 42), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)

        border_color = DANGER if self._has_violation(idx) else SUCCESS
        container = tk.Frame(self.thumb_frame, bg=border_color, padx=2, pady=2, cursor="hand2")
        container.pack(side="left", padx=3)

        lbl = tk.Label(container, image=photo, bg=border_color, cursor="hand2")
        lbl.image = photo   # keep ref
        lbl.pack()

        # Number badge
        tk.Label(container, text=str(idx+1), font=("Courier New", 7),
                 fg="white", bg=border_color).pack()

        # Click to jump
        container.bind("<Button-1>", lambda e, i=idx: self._jump_to(i))
        lbl.bind("<Button-1>",       lambda e, i=idx: self._jump_to(i))

    def _has_violation(self, idx):
        """Check sidebar stats aren't useful here; inspect banner colour from stored array."""
        # Quick heuristic: check if the top-left pixel of the banner is reddish
        if idx >= len(self.annotated_images):
            return False
        arr = self.annotated_images[idx]
        r, g, b = arr[5, 5]   # top-left banner pixel in RGB
        return r > 150 and g < 80  # red dominant → violation banner

    def _jump_to(self, idx):
        self.img_index = idx
        self._refresh_image_canvas()

    def _highlight_thumbnail(self, active_idx):
        """Put a bright white border on the active thumbnail."""
        for i, container in enumerate(self.thumb_frame.winfo_children()):
            if i == active_idx:
                container.config(bg="#ffffff")
                for child in container.winfo_children():
                    child.config(bg="#ffffff")
            else:
                color = DANGER if self._has_violation(i) else SUCCESS
                container.config(bg=color)
                for child in container.winfo_children():
                    child.config(bg=color)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def _log(self, text):
        def _append():
            self.results_text.config(state="normal")
            self.results_text.insert("end", text + "\n")
            self.results_text.see("end")
            self.results_text.config(state="disabled")
        self.after(0, _append)

    def _update_stats_labels(self):
        self.lbl_processed.config(text=str(self.stats["processed"]))
        self.lbl_safe.config(text=str(self.stats["safe"]))
        self.lbl_violation.config(text=str(self.stats["violation"]))

    def _quit(self):
        self._stop_camera()
        self.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = WorkerSafetyApp()
    app.mainloop()
