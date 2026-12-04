"""
ตรวจจับสถานะดวงตาแบบเรียลไทม์ด้วยกล้องเว็บแคม โดยใช้ EARภ
สถานะที่รายงาน: "ตื่นปกติ", "ง่วง", "หลับแล้ว"
กด 'q' เพื่อออกจากโปรแกรม
"""

import json
import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "face_landmarker.task")
CALIBRATION_FILE = os.path.join(BASE_DIR, "calibration_profile.json")
WINDOW_NAME = "Eye State Detector (EAR)"

# ---------- ค่าเริ่มต้น (ใช้ก่อน calibrate หรือถ้าไม่มีไฟล์ profile) ----------
DEFAULT_THRESHOLDS = {"drowsy": 0.25, "closed": 0.18}
DROWSY_CONSEC_SEC = 1.0       # ตาหรี่ต่อเนื่องกี่วินาทีถึงจะถือว่า "ง่วง"
SLEEP_CONSEC_SEC = 2.0        # ตาปิดต่อเนื่องกี่วินาทีถึงจะถือว่า "หลับแล้ว"
SMOOTH_WINDOW = 5             # ค่าเฉลี่ยเคลื่อนที่เพื่อลด noise ของ EAR
FACE_LOST_GRACE_SEC = 0.8     # ไม่พบใบหน้าได้กี่วินาทีก่อนจะ reset สถานะ (กันหลุดตอนตาหลับสนิท)
# --------------------------------------------------------------------

# ดัชนี landmark ของดวงตา (MediaPipe Face Mesh, 478 จุด)
# เรียงตามลำดับ [มุมซ้าย, บนซ้าย, บนขวา, มุมขวา, ล่างขวา, ล่างซ้าย] แบบเดียวกับ EAR ดั้งเดิม (Soukupová & Čech)
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]

# ขั้นตอนของ Calibration: (คีย์, ข้อความบนจอ, ระยะเวลาเก็บข้อมูล วินาที)
CALIBRATION_STAGES = [
    {"key": "normal", "instruction": "ลืมตาและกระพริบตาตามปกติ", "duration": 35},
    {"key": "wide_open", "instruction": "ลืมตาค้างเต็มที่ (เบิ่งตากว้างสุด)", "duration": 3},
    {"key": "drowsy", "instruction": "ทำตาง่วง (หรี่ตาลงครึ่งหนึ่ง)", "duration": 3},
    {"key": "closed", "instruction": "หลับตา", "duration": 3},
]
PREP_SECONDS = 4   # เวลาเตรียมตัวก่อนเริ่มเก็บข้อมูลแต่ละขั้นตอน
MIN_SAMPLES_PER_STAGE = 8

BUTTON_RECT = (20, 20, 300, 65)  # x1, y1, x2, y2

# ฟอนต์ที่รองรับภาษาไทยบน Windows (ลองหลายตัวตามลำดับ)
_THAI_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\tahoma.ttf",
    r"C:\Windows\Fonts\leelawui.ttf",
    r"C:\Windows\Fonts\angsa.ttf",
]


def load_thai_font(size=32):
    for path in _THAI_FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_HUGE = load_thai_font(44)
FONT_BIG = load_thai_font(32)
FONT_MED = load_thai_font(24)
FONT_SMALL = load_thai_font(20)


def draw_thai_text(frame_bgr, text, pos, font, color_bgr, anchor=None):
    """วาดข้อความไทยลงบนเฟรม OpenCV (BGR) โดยใช้ PIL"""
    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    draw.text(pos, text, font=font, fill=color_rgb, anchor=anchor)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def draw_translucent_box(frame, x1, y1, x2, y2, alpha=0.55, color=(0, 0, 0)):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


def euclidean(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def eye_aspect_ratio(landmarks, eye_idx, w, h):
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_idx]
    p1, p2, p3, p4, p5, p6 = pts
    vertical1 = euclidean(p2, p6)
    vertical2 = euclidean(p3, p5)
    horizontal = euclidean(p1, p4)
    if horizontal == 0:
        return 0.0
    return (vertical1 + vertical2) / (2.0 * horizontal)


def classify_state(ear, closed_since, drowsy_since, now, thresholds):
    """คืนค่า (สถานะ, closed_since, drowsy_since) ที่อัปเดตแล้ว"""
    if ear < thresholds["closed"]:
        if closed_since is None:
            closed_since = now
        drowsy_since = drowsy_since or now
        duration = now - closed_since
        if duration >= SLEEP_CONSEC_SEC:
            return "หลับแล้ว", closed_since, drowsy_since
        return "ง่วง", closed_since, drowsy_since

    elif ear < thresholds["drowsy"]:
        closed_since = None
        if drowsy_since is None:
            drowsy_since = now
        duration = now - drowsy_since
        if duration >= DROWSY_CONSEC_SEC:
            return "ง่วง", closed_since, drowsy_since
        return "ตื่นปกติ", closed_since, drowsy_since

    else:
        return "ตื่นปกติ", None, None


def load_thresholds():
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {"drowsy": data["ear_threshold_drowsy"], "closed": data["ear_threshold_closed"]}, data
        except Exception:
            pass
    return dict(DEFAULT_THRESHOLDS), None


def trim_edges(samples, frac=0.15):
    n = len(samples)
    if n < 5:
        return samples
    k = int(n * frac)
    trimmed = samples[k:n - k]
    return trimmed if trimmed else samples


def detect_blinks(timed_samples, open_ref):
    """timed_samples: list of (timestamp, ear). คืนสถิติการกระพริบตา"""
    if not timed_samples or open_ref <= 0:
        return {"blink_count": 0, "blink_rate_per_min": 0.0,
                "avg_blink_duration_sec": 0.0, "avg_blink_depth": 0.0}

    blink_thresh = open_ref * 0.75
    blinks = []
    in_blink = False
    blink_start = None
    blink_min = None

    for t, ear in timed_samples:
        if ear < blink_thresh:
            if not in_blink:
                in_blink = True
                blink_start = t
                blink_min = ear
            else:
                blink_min = min(blink_min, ear)
        else:
            if in_blink:
                duration = t - blink_start
                if duration <= 0.6:  # กันไม่ให้การหลับตานิ่งๆ ถูกนับเป็นกระพริบ
                    blinks.append((duration, blink_min))
                in_blink = False

    timestamps = [t for t, _ in timed_samples]
    span_sec = max(max(timestamps) - min(timestamps), 1e-6)
    blink_count = len(blinks)
    blink_rate = blink_count / (span_sec / 60.0)
    avg_duration = float(np.mean([b[0] for b in blinks])) if blinks else 0.0
    avg_depth = float(np.mean([open_ref - b[1] for b in blinks])) if blinks else 0.0

    return {
        "blink_count": blink_count,
        "blink_rate_per_min": round(blink_rate, 1),
        "avg_blink_duration_sec": round(avg_duration, 3),
        "avg_blink_depth": round(avg_depth, 4),
    }


class Calibrator:
    """คุมสถานะการ Calibration ทีละขั้นตอน และคำนวณ threshold เฉพาะคน"""

    def __init__(self):
        self.active = False
        self.done_until = 0.0
        self.result_summary_lines = []
        self.error_message = None
        self._reset()

    def _reset(self):
        self.stage_index = -1
        self.mode = "prep"        # "prep" หรือ "record"
        self.stage_start = 0.0
        self.samples = {s["key"]: [] for s in CALIBRATION_STAGES}

    def start(self):
        self.active = True
        self.error_message = None
        self._reset()
        self.stage_index = 0
        self.mode = "prep"
        self.stage_start = time.time()

    def cancel(self):
        self.active = False
        self._reset()

    def current_stage(self):
        if 0 <= self.stage_index < len(CALIBRATION_STAGES):
            return CALIBRATION_STAGES[self.stage_index]
        return None

    def update(self, ear_avg, now):
        """เรียกทุกเฟรมระหว่าง calibrating; คืน overlay info สำหรับวาดจอ"""
        stage = self.current_stage()
        if stage is None:
            return None

        elapsed = now - self.stage_start

        if self.mode == "prep":
            remaining = PREP_SECONDS - elapsed
            if remaining <= 0:
                self.mode = "record"
                self.stage_start = now
                elapsed = 0
                remaining = stage["duration"]
            return {
                "phase": "prep",
                "instruction": stage["instruction"],
                "remaining": max(remaining, 0),
                "stage_no": self.stage_index + 1,
                "stage_total": len(CALIBRATION_STAGES),
            }

        # mode == "record"
        if ear_avg is not None:
            self.samples[stage["key"]].append((now, ear_avg))

        remaining = stage["duration"] - elapsed
        if remaining <= 0:
            self.stage_index += 1
            if self.stage_index >= len(CALIBRATION_STAGES):
                self._finish()
                return {"phase": "finished"}
            self.mode = "prep"
            self.stage_start = now
            next_stage = self.current_stage()
            return {
                "phase": "prep",
                "instruction": next_stage["instruction"],
                "remaining": PREP_SECONDS,
                "stage_no": self.stage_index + 1,
                "stage_total": len(CALIBRATION_STAGES),
            }

        return {
            "phase": "record",
            "instruction": stage["instruction"],
            "remaining": max(remaining, 0),
            "duration": stage["duration"],
            "stage_no": self.stage_index + 1,
            "stage_total": len(CALIBRATION_STAGES),
        }

    def _finish(self):
        normal = trim_edges([e for _, e in self.samples["normal"]])
        wide = trim_edges([e for _, e in self.samples["wide_open"]])
        drowsy = trim_edges([e for _, e in self.samples["drowsy"]])
        closed = trim_edges([e for _, e in self.samples["closed"]])

        if min(len(normal), len(wide), len(drowsy), len(closed)) < MIN_SAMPLES_PER_STAGE:
            self.error_message = "เก็บข้อมูลได้ไม่พอ (อาจไม่พบใบหน้าบางช่วง) กรุณาลองใหม่"
            self.active = False
            self._reset()
            return

        open_ref = float((np.percentile(normal, 75) + np.median(wide)) / 2.0)
        drowsy_ref = float(np.median(drowsy))
        closed_ref = float(np.median(closed))

        # กันค่าผิดเพี้ยนถ้าผู้ใช้ทำท่าสลับกันหรือค่าใกล้เคียงกันเกินไป
        if not (open_ref > drowsy_ref > closed_ref):
            self.error_message = ("ค่าที่วัดได้ไม่เป็นไปตามลำดับที่คาด (เปิด > ง่วง > หลับ) "
                                   "กรุณาทำตามคำแนะนำแต่ละขั้นตอนให้ชัดเจนแล้วลองใหม่")
            self.active = False
            self._reset()
            return

        threshold_drowsy = (open_ref + drowsy_ref) / 2.0
        threshold_closed = (drowsy_ref + closed_ref) / 2.0

        blink_stats = detect_blinks(self.samples["normal"], open_ref)

        profile = {
            "ear_open_ref": round(open_ref, 4),
            "ear_drowsy_ref": round(drowsy_ref, 4),
            "ear_closed_ref": round(closed_ref, 4),
            "ear_threshold_drowsy": round(threshold_drowsy, 4),
            "ear_threshold_closed": round(threshold_closed, 4),
            "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            **blink_stats,
        }

        with open(CALIBRATION_FILE, "w", encoding="utf-8") as f:
            json.dump(profile, f, ensure_ascii=False, indent=2)

        self.result_summary_lines = [
            f"เปิดตาปกติ: {profile['ear_open_ref']:.3f}  |  ตาง่วง: {profile['ear_drowsy_ref']:.3f}  |  หลับตา: {profile['ear_closed_ref']:.3f}",
            f"เกณฑ์ใหม่ -> ง่วง: {profile['ear_threshold_drowsy']:.3f}  |  หลับ: {profile['ear_threshold_closed']:.3f}",
            f"อัตรากระพริบตา: {profile['blink_rate_per_min']:.1f} ครั้ง/นาที  |  ระยะเวลาเฉลี่ย: {profile['avg_blink_duration_sec']:.2f} วิ",
        ]

        self.active = False
        self.done_until = time.time() + 5.0
        self._reset()
        return profile


def make_mouse_callback(state):
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            x1, y1, x2, y2 = BUTTON_RECT
            if x1 <= x <= x2 and y1 <= y <= y2:
                state["start_requested"] = True
    return on_mouse


def draw_idle_button(frame, calibrating):
    x1, y1, x2, y2 = BUTTON_RECT
    label = "กำลัง Calibrate..." if calibrating else "เริ่ม Calibration (C)"
    bg = (60, 60, 60) if calibrating else (40, 120, 40)
    cv2.rectangle(frame, (x1, y1), (x2, y2), bg, -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
    frame = draw_thai_text(frame, label, (x1 + 12, y1 + 10), FONT_MED, (255, 255, 255))
    return frame


def draw_calibration_overlay(frame, w, h, info):
    frame = draw_translucent_box(frame, 0, h // 2 - 110, w, h // 2 + 110, alpha=0.6)

    phase = info["phase"]
    stage_label = f"ขั้นตอนที่ {info['stage_no']}/{info['stage_total']}"

    if phase == "prep":
        headline = "เตรียมตัว"
        sub = f"ต่อไป: {info['instruction']}"
        sub_color = (0, 220, 255)
        countdown = f"{info['remaining']:.0f}"
    else:
        headline = info["instruction"]
        sub = stage_label
        sub_color = (220, 220, 220)
        countdown = f"{info['remaining']:.0f}"

    frame = draw_thai_text(frame, stage_label, (w // 2, h // 2 - 90), FONT_SMALL,
                            (200, 200, 200), anchor="ma")
    frame = draw_thai_text(frame, headline, (w // 2, h // 2 - 55), FONT_HUGE,
                            (0, 220, 255), anchor="ma")
    frame = draw_thai_text(frame, sub, (w // 2, h // 2 + 5), FONT_SMALL,
                            sub_color, anchor="ma")
    frame = draw_thai_text(frame, countdown, (w // 2, h // 2 + 35), FONT_HUGE,
                            (255, 255, 255), anchor="ma")
    return frame


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"ไม่พบไฟล์โมเดล: {MODEL_PATH}")
        print("ดาวน์โหลดจาก: "
              "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("เปิดกล้องไม่สำเร็จ ตรวจสอบว่ามีกล้องเชื่อมต่ออยู่")
        return

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    thresholds, profile = load_thresholds()
    if profile:
        print(f"โหลด calibration profile เดิม: threshold ง่วง={thresholds['drowsy']:.3f}, "
              f"หลับ={thresholds['closed']:.3f}")

    cv2.namedWindow(WINDOW_NAME)
    mouse_state = {"start_requested": False}
    cv2.setMouseCallback(WINDOW_NAME, make_mouse_callback(mouse_state))

    calibrator = Calibrator()

    ear_history = []
    closed_since = None
    drowsy_since = None
    no_face_since = None
    state = "ไม่พบใบหน้า"
    ear_avg = None
    start_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            now = time.time()

            if result.face_landmarks:
                no_face_since = None
                landmarks = result.face_landmarks[0]

                left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                ear = (left_ear + right_ear) / 2.0

                ear_history.append(ear)
                if len(ear_history) > SMOOTH_WINDOW:
                    ear_history.pop(0)
                ear_avg = sum(ear_history) / len(ear_history)

                state, closed_since, drowsy_since = classify_state(
                    ear_avg, closed_since, drowsy_since, now, thresholds
                )

                for idx in LEFT_EYE + RIGHT_EYE:
                    x, y = int(landmarks[idx].x * w), int(landmarks[idx].y * h)
                    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)
            else:
                # อาจตรวจจับใบหน้าไม่ได้ชั่วขณะตอนตาหลับสนิท (eye landmark หาย)
                # จึงให้ช่วงผ่อนผันก่อน reset ตัวจับเวลา ไม่ให้ "หลับแล้ว" ค้างที่ "ง่วง"
                if no_face_since is None:
                    no_face_since = now
                if now - no_face_since >= FACE_LOST_GRACE_SEC:
                    ear_history.clear()
                    closed_since = None
                    drowsy_since = None
                    state = "ไม่พบใบหน้า"
                    ear_avg = None

            # --- จัดการปุ่ม / คีย์เริ่ม Calibration ---
            key = cv2.waitKey(1) & 0xFF
            if (mouse_state["start_requested"] or key == ord('c')) and not calibrator.active:
                calibrator.start()
            mouse_state["start_requested"] = False

            if calibrator.active:
                info = calibrator.update(ear_avg, now)
                if info and info["phase"] != "finished":
                    frame = draw_calibration_overlay(frame, w, h, info)
                elif info and info["phase"] == "finished":
                    pass  # เฟรมถัดไปจะเข้าสถานะ done_until
            elif calibrator.error_message:
                frame = draw_translucent_box(frame, 0, h // 2 - 50, w, h // 2 + 50)
                frame = draw_thai_text(frame, calibrator.error_message, (w // 2, h // 2),
                                        FONT_MED, (0, 0, 255), anchor="mm")
                if key != 255:
                    calibrator.error_message = None
            elif calibrator.done_until > now:
                frame = draw_translucent_box(frame, 0, h // 2 - 90, w, h // 2 + 90)
                frame = draw_thai_text(frame, "Calibration เสร็จสิ้น!", (w // 2, h // 2 - 70),
                                        FONT_BIG, (0, 220, 0), anchor="ma")
                for i, line in enumerate(calibrator.result_summary_lines):
                    frame = draw_thai_text(frame, line, (w // 2, h // 2 - 25 + i * 30),
                                            FONT_SMALL, (255, 255, 255), anchor="ma")
                thresholds, _ = load_thresholds()
            else:
                color = {
                    "ตื่นปกติ": (0, 200, 0),
                    "ง่วง": (0, 165, 255),
                    "หลับแล้ว": (0, 0, 255),
                    "ไม่พบใบหน้า": (128, 128, 128),
                }.get(state, (255, 255, 255))

                frame = draw_idle_button(frame, calibrating=False)
                frame = draw_thai_text(frame, f"สถานะ: {state}", (20, 85), FONT_BIG, color)
                if ear_avg is not None:
                    frame = draw_thai_text(frame, f"EAR: {ear_avg:.3f}", (20, 125), FONT_SMALL, (255, 255, 255))

            if calibrator.active:
                frame = draw_idle_button(frame, calibrating=True)

            cv2.imshow(WINDOW_NAME, frame)
            if key == ord('q'):
                break
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
