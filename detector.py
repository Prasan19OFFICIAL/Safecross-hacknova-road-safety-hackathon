import argparse
import csv
import os
import threading
import time
from collections import defaultdict, deque

import cv2
from ultralytics import YOLO

from logic import (
    approaching,
    dist_to_zone,
    is_fast,
    is_rider,
    needs_review,
    speed,
    vehicle_label,
    verdict,
)

EVIDENCE_DIR = "evidence"
EVENTS_FILE = "events.csv"
FIELDNAMES = [
    "time_s",
    "vehicle_id",
    "vehicle_type",
    "speed_before_px_s",
    "speed_after_px_s",
    "fast",
    "result",
    "review_status",
    "evidence_image",
    "evidence_clip",
]

try:
    import winsound
except ImportError:
    winsound = None

_last_alarm = 0.0
_alarm_lock = threading.Lock()


def trigger_alarm(fast=False, enabled=True):
    """Play a non-blocking laptop warning beep with a short cooldown."""
    global _last_alarm
    if not enabled:
        return
    now_mono = time.monotonic()
    with _alarm_lock:
        if now_mono - _last_alarm < 1.0:
            return
        _last_alarm = now_mono

    def _beep():
        if winsound is not None:
            if fast:
                winsound.Beep(1800, 160)
                winsound.Beep(1800, 160)
            else:
                winsound.Beep(1100, 220)
        else:
            print("\a", end="", flush=True)

    threading.Thread(target=_beep, daemon=True).start()


def clear_old_evidence(directory):
    os.makedirs(directory, exist_ok=True)
    for name in os.listdir(directory):
        if name.startswith("event_") and (name.endswith(".jpg") or name.endswith(".mp4")):
            try:
                os.remove(os.path.join(directory, name))
            except OSError:
                pass


def save_evidence(vid, event_time, snapshot, clip_frames, fps, size):
    """Save a short local evidence snapshot and clip for human review only."""
    stem = f"event_{vid}_{event_time:.1f}s".replace(".", "_")
    img_path = os.path.join(EVIDENCE_DIR, f"{stem}.jpg")
    clip_path = os.path.join(EVIDENCE_DIR, f"{stem}.mp4")

    if snapshot is not None:
        cv2.imwrite(img_path, snapshot)
    else:
        img_path = ""

    if clip_frames:
        writer = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        for fr in clip_frames:
            writer.write(fr)
        writer.release()
    else:
        clip_path = ""

    return img_path, clip_path


def main():
    ap = argparse.ArgumentParser(description="SafeCross crossing detector (prototype)")
    ap.add_argument("--video", default="sample_videos/road.mp4")
    ap.add_argument("--zone", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    ap.add_argument(
        "--fast",
        type=float,
        default=0.25,
        help="screen-speed threshold as a fraction of frame width per second (default: 0.25)",
    )
    ap.add_argument("--no-show", action="store_true", help="run without a preview window")
    ap.add_argument("--no-sound", action="store_true", help="disable the laptop beep alarm")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    ok, first = cap.read()
    if not ok:
        raise SystemExit(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    height, width = first.shape[:2]

    zone = tuple(args.zone) if args.zone else None
    if not zone:
        zone = cv2.selectROI("Drag a box over the crossing, press ENTER", first, False)
        cv2.destroyAllWindows()
    if zone[2] == 0 or zone[3] == 0:
        raise SystemExit("No crossing zone selected.")
    print(f"Using zone: --zone {zone[0]} {zone[1]} {zone[2]} {zone[3]} | --fast {args.fast}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    clear_old_evidence(EVIDENCE_DIR)

    model = YOLO("yolo11n.pt")
    out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    history = defaultdict(lambda: deque(maxlen=max(10, int(fps * 4))))
    clip_buffer = deque(maxlen=max(15, int(fps * 2.5)))
    pending, done = {}, set()
    event_count = 0
    fast_count = 0
    review_count = 0
    frame_no = 0
    fast_px_threshold = args.fast * width

    with open(EVENTS_FILE, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDNAMES)
        wr.writeheader()
        f.flush()

        def finish(vid):
            nonlocal event_count, fast_count, review_count
            w = pending.pop(vid)
            after = speed(history[vid], w["time"] + 0.5, w["time"] + 1.5)
            fast_flag = bool(
                w["fast"]
                or is_fast(w["before"], width, args.fast)
                or is_fast(after, width, args.fast)
            )
            result = verdict(w["before"], after)
            flagged = needs_review(result, fast_flag)
            img_path, clip_path = ("", "")
            if flagged:
                review_count += 1
                img_path, clip_path = save_evidence(
                    vid,
                    w["time"],
                    w["snapshot"],
                    list(clip_buffer),
                    fps,
                    (width, height),
                )
            if fast_flag:
                fast_count += 1
            event_count += 1
            wr.writerow(
                {
                    "time_s": round(w["time"], 1),
                    "vehicle_id": vid,
                    "vehicle_type": w["vehicle_type"],
                    "speed_before_px_s": "" if w["before"] is None else round(w["before"], 2),
                    "speed_after_px_s": "" if after is None else round(after, 2),
                    "fast": fast_flag,
                    "result": result,
                    "review_status": "pending review" if flagged else "logged only",
                    "evidence_image": img_path,
                    "evidence_clip": clip_path,
                }
            )
            f.flush()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                now = frame_no / fps
                frame_no += 1

                r = model.track(frame, classes=[0, 2, 3, 5, 7], persist=True, verbose=False)[0]
                boxes = r.boxes.xyxy.tolist()
                classes = r.boxes.cls.int().tolist()
                ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [None] * len(boxes)
                bikes = [b for b, c in zip(boxes, classes) if c == 3]

                person_in_zone = any(
                    c == 0
                    and not any(is_rider(b, k) for k in bikes)
                    and dist_to_zone(((b[0] + b[2]) / 2, b[3]), zone) == 0
                    for b, c in zip(boxes, classes)
                )

                new_triggers = []
                for box, c, i in zip(boxes, classes, ids):
                    x1, y1, x2, y2 = map(int, box)
                    if c == 0:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        continue
                    if c not in (2, 3, 5, 7) or i is None:
                        continue

                    vtype = vehicle_label(c)
                    history[i].append((now, ((x1 + x2) / 2, y2)))
                    curr_speed = speed(history[i], now - 0.8, now)
                    curr_fast = is_fast(curr_speed, width, args.fast)

                    color = (0, 0, 255) if (person_in_zone and curr_fast) else (255, 160, 0)
                    thick = 3 if (person_in_zone and curr_fast) else 2
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)

                    label = f"{vtype} #{i}"
                    if curr_speed is not None:
                        label += f" {curr_speed:.0f}px/s"
                    if person_in_zone and curr_fast:
                        label += " FAST"
                    cv2.putText(
                        frame,
                        label,
                        (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )

                    if i in pending and curr_fast:
                        pending[i]["fast"] = True

                    if person_in_zone and i not in done and approaching(history[i], zone, width * 0.35):
                        done.add(i)
                        before_spd = speed(history[i], now - 1.0, now)
                        fast_now = is_fast(before_spd, width, args.fast) or curr_fast
                        pending[i] = {
                            "time": now,
                            "vehicle_type": vtype,
                            "before": before_spd,
                            "fast": fast_now,
                            "snapshot": None,
                        }
                        new_triggers.append(i)

                zx, zy, zw, zh = zone
                zone_color = (0, 0, 255) if person_in_zone else (0, 255, 255)
                cv2.rectangle(frame, (zx, zy), (zx + zw, zy + zh), zone_color, 2)

                any_fast = any(w["fast"] for w in pending.values())
                if pending:
                    if any_fast:
                        cv2.rectangle(frame, (0, 0), (width, 64), (0, 0, 200), -1)
                        cv2.putText(
                            frame,
                            "FAST VEHICLE! SLOW DOWN",
                            (20, 44),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.1,
                            (255, 255, 255),
                            3,
                        )
                        trigger_alarm(fast=True, enabled=not args.no_sound)
                    else:
                        cv2.rectangle(frame, (0, 0), (width, 64), (0, 0, 255), -1)
                        cv2.putText(
                            frame,
                            "SLOW: PERSON CROSSING",
                            (20, 44),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.1,
                            (255, 255, 255),
                            3,
                        )
                        trigger_alarm(fast=False, enabled=not args.no_sound)

                status = f"t={now:.1f}s | fast >= {fast_px_threshold:.0f} px/s"
                if person_in_zone:
                    status += " | PERSON IN CROSSING"
                cv2.rectangle(frame, (0, height - 30), (width, height), (20, 20, 20), -1)
                cv2.putText(
                    frame,
                    status,
                    (12, height - 9),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (240, 240, 240),
                    1,
                )

                for vid in new_triggers:
                    if vid in pending:
                        pending[vid]["snapshot"] = frame.copy()

                clip_buffer.append(frame.copy())
                out.write(frame)

                for i in [i for i, w in pending.items() if now > w["time"] + 1.5]:
                    finish(i)

                if not args.no_show:
                    cv2.imshow("SafeCross (q to quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            for i in list(pending):
                finish(i)
        finally:
            cap.release()
            out.release()
            if not args.no_show:
                cv2.destroyAllWindows()

    print(
        f"{event_count} warning(s), {fast_count} fast, {review_count} flagged for human review. "
        f"Saved {EVENTS_FILE}, output.mp4, and {EVIDENCE_DIR}/"
    )


if __name__ == "__main__":
    main()
