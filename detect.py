print("Starting Worker Safety Detection...")

from ultralytics import YOLO
import cv2
import os
import glob
from tkinter import Tk, filedialog

# ── Load model ──
MODEL_PATH = r'C:\Users\waqas\Desktop\worker_safety_project\models\best.pt'
model = YOLO(MODEL_PATH)
print("✅ Model loaded!")

VIOLATION_CLASSES = ['NO-Hardhat', 'NO-Safety Vest', 'NO-Mask']
OUTPUT_DIR = r'C:\Users\waqas\Desktop\worker_safety_project\output'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════

def draw_banner(frame, violations):
    """Draw top status banner and return annotated frame."""
    h, w = frame.shape[:2]
    if violations:
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 200), -1)
        cv2.putText(frame,
            f"VIOLATION: {', '.join(set(violations))}",
            (20, 55), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 3)
    else:
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 180, 0), -1)
        cv2.putText(frame,
            "ALL WORKERS SAFE",
            (20, 55), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 3)
    return frame


def draw_bottom_bar(frame, detected_classes, hint_text):
    """Draw bottom info bar with detected classes and key hints."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 50), (w, h), (30, 30, 30), -1)
    detected_text = ', '.join(detected_classes) if detected_classes else 'Scanning...'
    cv2.putText(frame,
        f"Detected: {detected_text}",
        (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)
    cv2.putText(frame,
        hint_text,
        (w - 370, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 255), 1)
    return frame


def run_detection(frame):
    """Run YOLO on a frame and return (annotated_frame, detected_classes, violations)."""
    results = model.predict(frame, conf=0.5, verbose=False)
    annotated = results[0].plot()
    detected_classes = [model.names[int(c)] for c in results[0].boxes.cls]
    violations = [d for d in detected_classes if d in VIOLATION_CLASSES]
    return annotated, detected_classes, violations


def pick_images_dialog():
    """Open a file dialog and return list of selected image paths."""
    root = Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    paths = filedialog.askopenfilenames(
        title="Select images for detection",
        filetypes=[
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
            ("All files", "*.*")
        ]
    )
    root.destroy()
    return list(paths)


# ════════════════════════════════════════════════
#  MODE 1 – LIVE CAMERA
# ════════════════════════════════════════════════

def run_live_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Webcam failed!")
        return 'menu'

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow('Worker Safety Monitor', cv2.WINDOW_NORMAL)
    cv2.setWindowProperty('Worker Safety Monitor',
                          cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN)

    print("\n✅ Camera opened in FULLSCREEN!")
    print("  Q = Quit to menu")
    print("  F = Toggle fullscreen/windowed")
    print("  I = Switch to Image mode\n")

    is_fullscreen = True

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Cannot read frame!")
            break

        annotated, detected_classes, violations = run_detection(frame)
        draw_banner(annotated, violations)
        draw_bottom_bar(annotated, detected_classes, "Q=Menu  F=Fullscreen  I=Image Mode")

        cv2.imshow('Worker Safety Monitor', annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Returning to menu...")
            break

        elif key == ord('i'):
            print("Switching to Image mode...")
            cap.release()
            cv2.destroyAllWindows()
            return 'image'

        elif key == ord('f'):
            if is_fullscreen:
                cv2.setWindowProperty('Worker Safety Monitor',
                                      cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_NORMAL)
                cv2.resizeWindow('Worker Safety Monitor', 1280, 720)
                is_fullscreen = False
                print("Switched to windowed mode")
            else:
                cv2.setWindowProperty('Worker Safety Monitor',
                                      cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN)
                is_fullscreen = True
                print("Switched to fullscreen mode")

    cap.release()
    cv2.destroyAllWindows()
    return 'menu'


# ════════════════════════════════════════════════
#  MODE 2 – IMAGE DETECTION
# ════════════════════════════════════════════════

def run_image_mode():
    print("\n📂 Opening file picker — select one or more images...")
    image_paths = pick_images_dialog()

    if not image_paths:
        print("⚠️  No images selected.")
        input("Press Enter to return to menu...")
        return 'menu'

    print(f"\n✅ {len(image_paths)} image(s) selected. Processing...\n")

    results_summary = []

    for idx, path in enumerate(image_paths):
        frame = cv2.imread(path)
        if frame is None:
            print(f"  ⚠️  Could not read: {path}")
            continue

        annotated, detected_classes, violations = run_detection(frame)
        draw_banner(annotated, violations)

        # Build hint text for bottom bar
        hint = f"Image {idx+1}/{len(image_paths)}  |  SPACE=Next  C=Camera  Q=Menu"
        draw_bottom_bar(annotated, detected_classes, hint)

        # Save annotated image
        filename = os.path.basename(path)
        name, ext = os.path.splitext(filename)
        save_path = os.path.join(OUTPUT_DIR, f"{name}_detected{ext}")
        cv2.imwrite(save_path, annotated)

        # Log result
        status = f"VIOLATION ({', '.join(set(violations))})" if violations else "SAFE"
        print(f"  [{idx+1}/{len(image_paths)}] {filename} → {status}")
        print(f"    Detected: {', '.join(detected_classes) if detected_classes else 'None'}")
        print(f"    Saved  : {save_path}\n")
        results_summary.append((filename, status, detected_classes))

        # Show window
        win_title = f"Worker Safety Monitor — Image {idx+1}/{len(image_paths)}"
        cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_title, 1280, 720)
        cv2.imshow(win_title, annotated)

        while True:
            key = cv2.waitKey(0) & 0xFF

            if key == ord(' ') or key == 13:   # SPACE or ENTER → next image
                cv2.destroyWindow(win_title)
                break

            elif key == ord('c'):              # C → switch to camera
                print("Switching to Camera mode...")
                cv2.destroyAllWindows()
                return 'camera'

            elif key == ord('q'):              # Q → back to menu
                print("Returning to menu...")
                cv2.destroyAllWindows()
                return 'menu'

    cv2.destroyAllWindows()

    # ── Print final summary ──
    print("=" * 55)
    print("  DETECTION SUMMARY")
    print("=" * 55)
    for fname, status, cls in results_summary:
        print(f"  {fname:<35} {status}")
    print("=" * 55)
    print(f"  Annotated images saved to: {OUTPUT_DIR}")
    print("=" * 55)

    print("\nOptions: [C] Camera mode  [I] Process more images  [Q] Quit")
    while True:
        choice = input("Enter choice: ").strip().lower()
        if choice == 'c':
            return 'camera'
        elif choice == 'i':
            return 'image'
        elif choice == 'q':
            return 'quit'
        else:
            print("  Invalid — enter C, I, or Q.")


# ════════════════════════════════════════════════
#  MAIN MENU
# ════════════════════════════════════════════════

def show_menu():
    print("\n" + "=" * 45)
    print("   WORKER SAFETY DETECTION SYSTEM")
    print("=" * 45)
    print("  [1]  Live Camera Detection")
    print("  [2]  Image Upload & Detection")
    print("  [Q]  Quit")
    print("=" * 45)
    while True:
        choice = input("Select mode: ").strip().lower()
        if choice in ('1', 'camera'):
            return 'camera'
        elif choice in ('2', 'image'):
            return 'image'
        elif choice in ('q', 'quit'):
            return 'quit'
        else:
            print("  Invalid — enter 1, 2, or Q.")


# ════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════

def main():
    mode = show_menu()

    while mode != 'quit':
        if mode == 'camera':
            mode = run_live_camera()
        elif mode == 'image':
            mode = run_image_mode()
        elif mode == 'menu':
            mode = show_menu()

    print("\n✅ Worker Safety Detection stopped. Goodbye!")


if __name__ == '__main__':
    main()