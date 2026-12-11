"""People tracking + door-line in/out + named attendance + multi-zone dwell time.

Needs faceid.py next to it and enrolled photos in faces/ (see enroll.py).
Set USE_FACES = False to run without face recognition.
"""
from collections import defaultdict
from datetime import datetime
import csv
import json
import math
import os
import threading
import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ================= settings =================
# to capture photo: python enroll.py capture --name xxx
# export CAM_URL="rtsp://admin:123456@192.168.1.41:554/streaming/channels/101"
# python enroll.py live --source rtsp://user:pass@ip/stream --match --auto-new
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def configured_camera_url():
    config_path = os.path.join(SCRIPT_DIR, 'camera_url.txt')
    if not os.path.isfile(config_path):
        return None

    with open(config_path, encoding='utf-8-sig') as config_file:
        value = config_file.read().strip()
    if not value:
        return None

    first_line = value.splitlines()[0].strip()
    if first_line.startswith('export '):
        first_line = first_line[len('export '):].strip()
    value = first_line
    if first_line.startswith('CAM_URL='):
        value = first_line.split('=', 1)[1].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1]
    if not value.lower().startswith(('rtsp://', 'http://', 'https://')):
        raise ValueError(f"{config_path} must contain a CAM_URL RTSP/HTTP URL")
    return value


INPUT = (
    os.environ.get('CAM_URL')
    or configured_camera_url()
    or os.path.abspath(os.path.join(SCRIPT_DIR, '..', 'room.mp4'))
)   # video file or RTSP URL
ZONES_FILE = os.path.join(SCRIPT_DIR, 'zones.json')
REDRAW =False                # True = draw door lines & time-spent zones on startup

USE_FACES = True
RECOG_EVERY = 4               # check unnamed tracks every N frames
REVERIFY_EVERY = 16           # re-check named tracks every N frames to catch ID switches
REVERIFY_MARGIN = 0.12        # extra similarity margin needed to flip an already-named track

LINE_DEADBAND = 25.0          # px perpendicular deadband around door line to prevent jitter
LINE_PROXIMITY_PX = 200.0     # max distance (px) from foot to door line segment to count crossing
CROSS_COOLDOWN_SEC = 1.2      # minimum seconds between two crossings on the same track
EXIT_DISAPPEAR_SEC = 2.5      # seconds unseen after vanishing right at door -> count as LEFT
EXIT_DISAPPEAR_SIDE_MAX = 80.0  # max inside signed distance (px) from door line when vanishing at door
MIN_AGE_SEC = 1.8             # seconds a track must live before it is trusted
LOST_SECONDS = 20.0           # seconds unseen before a person counts as gone (avoid brief pauses)
START_GRACE_SEC = 8.0         # people first seen inside in this period start "inside"
DOOR_SIDE_HYSTERESIS = LINE_DEADBAND
INFERRED_DIRECTION_MIN = 45.0 # cumulative px movement needed to infer exit direction

FACE_THRESH = 0.50            # higher = fewer wrong names
FACE_VOTES = 3                # matching frames needed in window before a name sticks

YOLO_MODEL = "yolo26n.pt"     # yolov8s.pt is faster if latency spikes
IMGSZ = 640                   # 960

DEBUG_DOOR = True

DOOR_LINES = []               # list[((x1, y1), (x2, y2))]
DOOR_LINE_SIGN = 1.0          # +1.0 or -1.0 so positive signed distance = inside room
DWELL_ZONES = {}              # dict[str, np.ndarray] -> zone_name: polygon points
LIVE = str(INPUT).lower().startswith(('rtsp', 'http'))


def fmt_duration(seconds):
    total = max(0, int(round(seconds)))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class LatestFrameReader:
    """Reads RTSP/HTTP frames in a background thread so inference never lags on stale buffers."""

    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.lock = threading.Lock()
        self.frame = None
        self.ok = False
        self.stopped = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def get_fps(self):
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps > 120:
            return 25.0
        return fps

    def _loop(self):
        while not self.stopped:
            ok, frm = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            with self.lock:
                self.ok = True
                self.frame = frm

    def read(self, timeout=2.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self.lock:
                if self.ok and self.frame is not None:
                    frm = self.frame.copy()
                    self.frame = None
                    return True, frm
            time.sleep(0.01)
        return False, None

    def release(self):
        self.stopped = True
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.cap.release()


# ================= door line & dwell zone picker =================
def _point_to_segment_dist(pt, p1, p2):
    px, py = float(pt[0]), float(pt[1])
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    vx, vy = x2 - x1, y2 - y1
    wx, wy = px - x1, py - y1
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-6:
        return float(math.hypot(px - x1, py - y1))
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
    proj_x = x1 + t * vx
    proj_y = y1 + t * vy
    return float(math.hypot(px - proj_x, py - proj_y))


def signed_line_dist(pt, line_seg, sign=1.0):
    """Signed perpendicular distance (px) from pt to line segment p1->p2."""
    p1, p2 = line_seg
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    seg_len = math.hypot(x2 - x1, y2 - y1)
    if seg_len <= 1e-6:
        return -1e9
    cross = (x2 - x1) * (float(pt[1]) - y1) - (y2 - y1) * (float(pt[0]) - x1)
    return sign * (cross / seg_len)


def nearest_door_line_metrics(pt, lines, sign=1.0):
    """Return (signed_side_dist_to_closest_line, dist_to_closest_segment)."""
    if not lines:
        return -1e9, 1e9
    best_seg_dist = 1e9
    best_signed = -1e9
    for seg in lines:
        sdist = _point_to_segment_dist(pt, seg[0], seg[1])
        if sdist < best_seg_dist:
            best_seg_dist = sdist
            best_signed = signed_line_dist(pt, seg, sign=sign)
    return best_signed, best_seg_dist


def _collect_door_lines_pass(base_img, window_title):
    """L-click: set start & end point of each door line | U: undo | C: clear | Enter: next"""
    lines, cur_pts = [], []

    def redraw():
        img = base_img.copy()
        for idx, (a, b) in enumerate(lines, start=1):
            cv2.line(img, a, b, (0, 0, 255), 3)
            cv2.circle(img, a, 5, (0, 255, 0), -1)
            cv2.circle(img, b, 5, (0, 0, 255), -1)
            mx, my = (a[0] + b[0]) // 2, (a[1] + b[1]) // 2
            cv2.putText(img, f"DoorLine_{idx}", (mx + 6, my - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        for p in cur_pts:
            cv2.circle(img, p, 5, (0, 255, 255), -1)
        cv2.putText(
            img,
            "DOOR LINE | Click 2 pts per line, U: undo, C: clear, Enter: next (dwell zones)",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        cv2.imshow(window_title, img)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            cur_pts.append((x, y))
            if len(cur_pts) == 2:
                lines.append((cur_pts[0], cur_pts[1]))
                cur_pts.clear()
            redraw()

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_title, on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            cv2.destroyAllWindows()
            raise SystemExit
        elif k in (ord('u'), ord('U')):
            if cur_pts:
                cur_pts.pop()
            elif lines:
                lines.pop()
            redraw()
        elif k in (ord('c'), ord('C')):
            lines.clear()
            cur_pts.clear()
            redraw()
        elif k in (13, 10):
            cur_pts.clear()
            break
    cv2.destroyWindow(window_title)
    return lines


def _collect_polygon_pass(base_img, window_title, color_bgr, prompt_text, named=False):
    """L-click: add point | R-click or N: close zone | U: undo | C: clear | Enter: next/done"""
    zones, cur = [], []

    def redraw():
        img = base_img.copy()
        for idx, z in enumerate(zones, start=1):
            pts = np.array(z['pts'] if named else z, np.int32)
            ov = img.copy()
            cv2.fillPoly(ov, [pts], color_bgr)
            img = cv2.addWeighted(ov, 0.25, img, 0.75, 0)
            cv2.polylines(img, [pts], True, color_bgr, 2)
            lbl = z['name'] if named else f"Z{idx}"
            cv2.putText(img, lbl, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bgr, 2)
        for p in cur:
            cv2.circle(img, p, 4, (0, 255, 255), -1)
        if len(cur) > 1:
            cv2.polylines(img, [np.array(cur, np.int32)], False, (0, 255, 255), 2)
        cv2.putText(
            img,
            prompt_text,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        cv2.imshow(window_title, img)

    def close_zone():
        if len(cur) >= 3:
            pts_copy = list(cur)
            cur.clear()
            if named:
                default_name = f"Zone_{len(zones) + 1}"
                try:
                    entered = input(f"Name for {default_name} [Enter for '{default_name}']: ").strip()
                except EOFError:
                    entered = ""
                zname = entered or default_name
                zones.append({"name": zname, "pts": pts_copy})
            else:
                zones.append(pts_copy)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            cur.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            close_zone()
        redraw()

    cv2.namedWindow(window_title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_title, on_mouse)
    redraw()
    while True:
        k = cv2.waitKey(20) & 0xFF
        if k == 27:
            cv2.destroyAllWindows()
            raise SystemExit
        elif k in (ord('n'), ord('N')):
            close_zone()
            redraw()
        elif k in (ord('u'), ord('U')) and cur:
            cur.pop()
            redraw()
        elif k in (ord('c'), ord('C')):
            zones.clear()
            cur.clear()
            redraw()
        elif k in (13, 10):
            close_zone()
            break
    cv2.destroyWindow(window_title)
    return zones


def pick_zones(video):
    """Draw 2-point DOOR lines (red) first, then named TIME-SPENT polygons (blue)."""
    cap = cv2.VideoCapture(video)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read the first frame")
    h, w = frame.shape[:2]
    scale = min(1.0, 1280 / w, 720 / h)
    base = cv2.resize(frame, None, fx=scale, fy=scale)

    print("Draw 1 or more DOOR lines (click 2 points per line, Enter when done)...")
    line_raw = _collect_door_lines_pass(base, "1. Draw DOOR lines (red)")

    print("Draw 1 or more TIME-SPENT zones (R-click/N to finish each zone, Enter when done)...")
    dwell_raw = _collect_polygon_pass(
        base,
        "2. Draw TIME-SPENT zones (blue)",
        (255, 160, 0),
        "TIME-SPENT | L-click: pt, R-click/N: new zone, U: undo, C: clear, Enter: save",
        named=True,
    )

    def unscale_pts(pts):
        return [[int(x / scale), int(y / scale)] for x, y in pts]

    lines_out = [[[int(a[0] / scale), int(a[1] / scale)], [int(b[0] / scale), int(b[1] / scale)]] for a, b in line_raw]
    dwell_out = []
    seen_names = set()
    for z in dwell_raw:
        base_n = z["name"]
        final_n = base_n
        suffix = 2
        while final_n in seen_names:
            final_n = f"{base_n}_{suffix}"
            suffix += 1
        seen_names.add(final_n)
        dwell_out.append({"name": final_n, "pts": unscale_pts(z["pts"])})

    return {"door_lines": lines_out, "door_line_sign": 1.0, "dwell": dwell_out}


def load_zones(video):
    if os.path.exists(ZONES_FILE) and not REDRAW:
        with open(ZONES_FILE) as f:
            data = json.load(f)
    else:
        data = pick_zones(video)
        with open(ZONES_FILE, 'w') as f:
            json.dump(data, f, indent=2)

    lines_out = []
    sign_val = 1.0

    if isinstance(data, list):
        dwell_map = {f"Zone_{i + 1}": np.array(z, np.int32) for i, z in enumerate(data)}
        return lines_out, sign_val, dwell_map

    if "door_lines" in data:
        for seg in data.get("door_lines", []):
            if len(seg) >= 2:
                lines_out.append(((float(seg[0][0]), float(seg[0][1])), (float(seg[1][0]), float(seg[1][1]))))
    elif "door" in data:
        for z in data.get("door", []):
            if len(z) >= 2:
                lines_out.append(((float(z[0][0]), float(z[0][1])), (float(z[1][0]), float(z[1][1]))))

    sign_val = float(data.get("door_line_sign", 1.0))
    if sign_val == 0:
        sign_val = 1.0

    dwell_raw = data.get("dwell", [])
    dwell_map = {}
    if isinstance(dwell_raw, dict):
        for k, v in dwell_raw.items():
            dwell_map[k] = np.array(v, np.int32)
    else:
        for i, item in enumerate(dwell_raw):
            if isinstance(item, dict):
                dwell_map[item.get("name", f"Zone_{i + 1}")] = np.array(item["pts"], np.int32)
            else:
                dwell_map[f"Zone_{i + 1}"] = np.array(item, np.int32)

    return lines_out, sign_val, dwell_map


# ================= door-line & dwell-zone logic =================
def is_initial_occupant(elapsed, door_side):
    return elapsed <= START_GRACE_SEC and door_side >= DOOR_SIDE_HYSTERESIS


def update_door_side_state(rec, door_side):
    previous = rec.get('door_side_state', 0)
    if door_side >= DOOR_SIDE_HYSTERESIS:
        observed = 1
    elif door_side <= -DOOR_SIDE_HYSTERESIS:
        observed = -1
    else:
        observed = 0

    if observed == previous:
        rec['door_side_candidate'] = None
        rec['door_side_candidate_frames'] = 0
        return previous, previous

    # If moving from outside (-1) into the threshold deadband (0), advance state to 0
    if observed == 0 and previous == -1:
        rec['door_side_candidate'] = None
        rec['door_side_candidate_frames'] = 0
        rec['door_side_state'] = 0
        return previous, 0

    if observed == 0:
        rec['door_side_candidate'] = None
        rec['door_side_candidate_frames'] = 0
        return previous, previous

    # Immediate flip to outside (-1) so fast exits before occlusion are not missed
    if observed == -1:
        rec['door_side_candidate'] = None
        rec['door_side_candidate_frames'] = 0
        rec['door_side_state'] = -1
        return previous, -1

    # Immediate flip to inside (+1) when crossing from outside/deadband near the door
    if previous <= 0:
        rec['door_side_candidate'] = None
        rec['door_side_candidate_frames'] = 0
        rec['door_side_state'] = 1
        return previous, 1

    if rec.get('door_side_candidate') == observed:
        rec['door_side_candidate_frames'] = rec.get('door_side_candidate_frames', 0) + 1
    else:
        rec['door_side_candidate'] = observed
        rec['door_side_candidate_frames'] = 1

    current = previous
    if rec['door_side_candidate_frames'] >= 2:
        current = observed
        rec['door_side_candidate'] = None
        rec['door_side_candidate_frames'] = 0

    rec['door_side_state'] = current
    return previous, current


def is_confirmed_entry(previous_side_state, current_side_state, near_door, prev_side=0.0, door_side=0.0):
    return (
        previous_side_state <= 0
        and current_side_state > 0
        and (near_door or prev_side < -DOOR_SIDE_HYSTERESIS or abs(door_side) < LINE_PROXIMITY_PX * 1.5)
    )

def update_exit_tracking(rec, prev_side, door_side, near_door):
    if rec['status'] not in ('inside', 'missing'):
        return False
    if near_door:
        if rec.get('exit_origin_side') is None:
            rec['exit_origin_side'] = max(prev_side, door_side)
        elif door_side > rec['exit_origin_side']:
            rec['exit_origin_side'] = door_side
    origin = rec.get('exit_origin_side')
    moved_outward_cumul = (origin is not None) and ((origin - door_side) >= INFERRED_DIRECTION_MIN)
    moving_outward_step = door_side < prev_side - 2.0
    moving_inward_step = door_side > prev_side + 5.0
    if moved_outward_cumul or (moving_outward_step and door_side < DOOR_SIDE_HYSTERESIS):
        rec['exit_approach'] = True
    elif moving_inward_step and door_side >= DOOR_SIDE_HYSTERESIS:
        rec['exit_approach'] = False
        rec['exit_origin_side'] = door_side
    elif door_side > DOOR_SIDE_HYSTERESIS * 2:
        rec['exit_approach'] = False
        rec['exit_origin_side'] = None
    if door_side <= -DOOR_SIDE_HYSTERESIS and (near_door or rec.get('exit_approach', False)):
        rec['exited_door'] = True
        return True
    return False


def matching_dwell_zones(pt, dwell_map):
    """Return names of all time-spent polygons containing pt."""
    if not dwell_map:
        return []
    p = (float(pt[0]), float(pt[1]))
    return [zname for zname, poly in dwell_map.items() if cv2.pointPolygonTest(poly, p, False) >= 0]


def stamp(frame_no, vfps):
    if LIVE:
        return datetime.now().strftime("%H:%M:%S")
    s = frame_no / vfps
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


def frame_generator(src, live):
    if live:
        reader = LatestFrameReader(src)
        try:
            while True:
                ok, frm = reader.read(timeout=3.0)
                if not ok or frm is None:
                    print("WARNING: timed out waiting for live frame")
                    continue
                yield frm
        finally:
            reader.release()
    else:
        cap = cv2.VideoCapture(src)
        try:
            while True:
                ok, frm = cap.read()
                if not ok or frm is None:
                    break
                yield frm
        finally:
            cap.release()


def main(tracker_file='custom_bytetrack.yaml'):
    global DOOR_LINES, DOOR_LINE_SIGN, DWELL_ZONES
    DOOR_LINES, DOOR_LINE_SIGN, DWELL_ZONES = load_zones(INPUT)
    print(f"Loaded {len(DOOR_LINES)} door line(s) and {len(DWELL_ZONES)} time-spent zone(s).")

    probe = cv2.VideoCapture(INPUT)
    vfps = probe.get(cv2.CAP_PROP_FPS)
    probe.release()
    if not vfps or vfps != vfps or vfps > 120:
        vfps = 25.0

    fid = None
    if USE_FACES:
        from faceid import FaceID
        fid = FaceID('faces', thresh=FACE_THRESH, votes_needed=FACE_VOTES)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = YOLO(YOLO_MODEL)
    model.to(device)
    print(f'Running detection on: {device}')

    records, events = {}, []
    names = {}                                            # effective tid -> person name
    person_to_tid = {}                                    # person name -> primary effective tid
    alias_to_tid = {}                                     # tracker tid -> effective record tid
    next_new_tid = 1
    attendance = {}                                       # name -> {'first': t, 'last': t}
    zone_sec_by_id = defaultdict(lambda: defaultdict(float))    # tid -> {zone_name: sec}
    zone_sec_by_name = defaultdict(lambda: defaultdict(float))  # person -> {zone_name: sec}
    n_in = n_out = 0
    frame_no = 0
    t0 = prev_s = None

    def clock():
        return time.time() if LIVE else frame_no / vfps

    def log(t, tid, ev, note=''):
        label_name = names.get(tid, '')
        events.append((t, tid, label_name, ev, note))
        print(f"[{t}] ID {tid} {label_name} {ev} {note}")

    def alloc_new_tid():
        nonlocal next_new_tid
        existing = set(records.keys()) | set(alias_to_tid.keys()) | set(alias_to_tid.values())
        while next_new_tid in existing:
            next_new_tid += 1
        tid_out = next_new_tid
        next_new_tid += 1
        return tid_out

    def reassign_to_old_id(tracker_tid, old_tid, person_name, t, now_s):
        """Reassign tracker_tid onto old_tid when a known person re-enters."""
        if tracker_tid == old_tid and old_tid in records:
            names[old_tid] = person_name
            person_to_tid[person_name] = old_tid
            records[old_tid].update(
                status='inside',
                left='',
                entered=t,
                entry_type='door (old ID)',
                dead=False,
                exited_door=False,
                exit_approach=False,
                exit_origin_side=None,
                last_cross_t=now_s,
            )
            return old_tid

        if tracker_tid in records and tracker_tid != old_tid:
            for zname, sec in list(zone_sec_by_id[tracker_tid].items()):
                if sec > 0:
                    zone_sec_by_id[old_tid][zname] += sec
            zone_sec_by_id.pop(tracker_tid, None)
            if records[tracker_tid]['status'] not in ('merged', 'reassigned'):
                records[tracker_tid]['status'] = 'reassigned'

        names.pop(tracker_tid, None)
        if fid:
            fid.reset(tracker_tid)
            fid.reset(old_tid)

        alias_to_tid[tracker_tid] = old_tid
        names[old_tid] = person_name
        person_to_tid[person_name] = old_tid

        if old_tid not in records:
            records[old_tid] = dict(
                born_at=now_s,
                seen_t=now_s,
                born_near=True,
                min_d=0.0,
                max_d=0.0,
                prev_d=0.0,
                prev_side=0.0,
                entry_origin_side=0.0,
                door_side_state=1,
                door_side_candidate=None,
                door_side_candidate_frames=0,
                initial=False,
                status='inside',
                entry_type='door (old ID)',
                entered=t,
                left='',
                last_seen=frame_no,
                last_pos=(0, 0),
                last_cross_t=now_s,
                dead=False,
                exited_door=False,
                exit_approach=False,
                exit_origin_side=None,
            )
        else:
            records[old_tid].update(
                status='inside',
                left='',
                entered=t,
                entry_type='door (old ID)',
                last_cross_t=now_s,
                dead=False,
                exited_door=False,
                exit_approach=False,
                exit_origin_side=None,
            )

        log(t, old_tid, 'REASSIGNED', f"(old ID {old_tid} for {person_name} from tracker ID {tracker_tid})")
        return old_tid

    def assign_name(tid, new_name, t, sim_score=None):
        """Bind name safely without overwriting active tracks or merging two visible people."""
        old_name = names.get(tid)
        if old_name == new_name:
            person_to_tid[new_name] = tid
            attendance.setdefault(new_name, {'first': t, 'last': t})['last'] = t
            return

        # Guard against single-frame profile/occlusion flips on an already-named track
        if old_name and old_name != new_name:
            if sim_score is None or sim_score < (FACE_THRESH + REVERIFY_MARGIN):
                return

        existing_tid = person_to_tid.get(new_name)
        if existing_tid is not None and existing_tid != tid and existing_tid in records:
            existing_age_frames = frame_no - records[existing_tid].get('last_seen', -1)
            cur_age_frames = frame_no - records.get(tid, {}).get('last_seen', frame_no)

            # Only merge if the existing track is genuinely unseen/stale AND not both visible
            if existing_age_frames >= 2 and cur_age_frames <= 1:
                target_tid = existing_tid
                for zname, sec in list(zone_sec_by_id[tid].items()):
                    if sec > 0:
                        zone_sec_by_id[target_tid][zname] += sec
                        zone_sec_by_name[new_name][zname] += sec
                zone_sec_by_id.pop(tid, None)

                if old_name and person_to_tid.get(old_name) == tid:
                    person_to_tid.pop(old_name, None)
                names.pop(tid, None)

                for k, v in list(alias_to_tid.items()):
                    if v == tid:
                        alias_to_tid[k] = target_tid
                alias_to_tid[tid] = target_tid

                if fid:
                    fid.reset(tid)

                if tid in records and records[tid]['status'] not in ('merged', 'reassigned'):
                    records[tid]['status'] = 'merged'

                records[target_tid]['seen_t'] = clock()
                records[target_tid]['last_seen'] = frame_no
                records[target_tid]['dead'] = False
                if records[target_tid]['status'] == 'missing':
                    records[target_tid]['status'] = 'inside'

                names[target_tid] = new_name
                person_to_tid[new_name] = target_tid
                attendance.setdefault(new_name, {'first': t, 'last': t})['last'] = t
                log(t, target_tid, 'MERGED', f"(consolidated ID {tid} into ID {target_tid} for {new_name})")
                return

            # If existing_tid is currently visible on screen, keep tid distinct so two people
            # never share the same ID or label
            if existing_age_frames <= 1:
                pass

        id_zones = zone_sec_by_id[tid]
        if old_name:
            for zname, sec in id_zones.items():
                if sec > 0:
                    zone_sec_by_name[old_name][zname] = max(0.0, zone_sec_by_name[old_name][zname] - sec)
            if person_to_tid.get(old_name) == tid:
                person_to_tid.pop(old_name, None)
        names[tid] = new_name
        if existing_tid is None or (frame_no - records.get(existing_tid, {}).get('last_seen', -1)) >= 2:
            person_to_tid[new_name] = tid
        for zname, sec in id_zones.items():
            if sec > 0:
                zone_sec_by_name[new_name][zname] += sec
        attendance.setdefault(new_name, {'first': t, 'last': t})['last'] = t

        log(t, tid, 'RECOGNIZED', f"(was {old_name})" if old_name else "")

    def _detect_person_name(raw_tid, crop):
        if fid is None or crop.size == 0:
            return None, "", None
        voted = fid.vote(raw_tid, crop)
        if not voted:
            return None, "", None
        if isinstance(voted, (tuple, list)):
            pname = voted[0]
            score_val = voted[1] if len(voted) > 1 and isinstance(voted[1], (int, float)) else None
            snote = f" (sim={score_val:.2f})" if score_val is not None else ""
            return pname, snote, score_val
        return voted, "", None

    cv2.namedWindow("Attendance", cv2.WINDOW_NORMAL)

    for img in frame_generator(INPUT, LIVE):
        frame_no += 1
        now_s = clock()
        if t0 is None:
            t0 = now_s
        dt = 0.0 if prev_s is None else max(0.0, now_s - prev_s)
        prev_s = now_s

        H, W = img.shape[:2]
        t = stamp(frame_no, vfps)

        res_list = list(model.track(
            source=img,
            imgsz=IMGSZ,
            tracker=tracker_file,
            classes=[0],
            persist=True,
            conf=0.25,
            iou=0.5,
            verbose=False,
        ))
        r = res_list[0] if res_list else None

        if r is not None and r.boxes is not None and r.boxes.id is not None:
            xyxy = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.int().cpu().tolist()
            for (x1, y1, x2, y2), raw_tid in zip(xyxy, ids):
                x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
                foot = ((x1 + x2) // 2, y2)
                door_side, seg_dist = nearest_door_line_metrics(foot, DOOR_LINES, sign=DOOR_LINE_SIGN)
                near_door = seg_dist <= LINE_PROXIMITY_PX
                active_dwell = matching_dwell_zones(foot, DWELL_ZONES)

                tid = alias_to_tid.get(raw_tid, raw_tid)
                rec = records.get(tid)
                was_missing = rec is not None and rec['status'] == 'missing'
                if rec is None:
                    initial = is_initial_occupant(now_s - t0, door_side)
                    rec = dict(
                        born_at=now_s,
                        seen_t=now_s,
                        born_near=near_door,
                        min_d=seg_dist,
                        max_d=seg_dist,
                        prev_d=seg_dist,
                        prev_side=door_side,
                        entry_origin_side=door_side,
                        door_side_state=(
                            1 if door_side >= DOOR_SIDE_HYSTERESIS
                            else -1 if door_side <= -DOOR_SIDE_HYSTERESIS
                            else 0
                        ),
                        door_side_candidate=None,
                        door_side_candidate_frames=0,
                        initial=initial,
                        status='inside' if initial else 'unconfirmed',
                        entry_type='present at start' if initial else '',
                        entered=t if initial else '',
                        left='',
                        last_seen=frame_no,
                        last_pos=foot,
                        last_cross_t=-1e9,
                        dead=False,
                        exited_door=False,
                        exit_approach=False,
                        exit_origin_side=None,
                    )
                    records[tid] = rec
                    if not initial:
                        print(
                            f"[{t}] NEW ID {tid} at {foot}, dist to door line {seg_dist:.0f}px "
                            f"-> {'near line' if near_door else 'away from line'}"
                        )

                # Accumulate time spent inside each matching TIME-SPENT polygon zone
                if active_dwell and dt > 0:
                    for zname in active_dwell:
                        zone_sec_by_id[tid][zname] += dt
                        if tid in names:
                            zone_sec_by_name[names[tid]][zname] += dt

                # ---- face recognition & periodic re-verification ----
                should_check = fid is not None and (
                    (tid not in names and frame_no % RECOG_EVERY == 0)
                    or (tid in names and frame_no % REVERIFY_EVERY == 0)
                )
                if should_check and x2 > x1 and y2 > y1:
                    head_y2 = max(y1 + 20, y1 + int(0.55 * (y2 - y1)))
                    crop = img[y1:head_y2, x1:x2]
                    person_name, sim_note, score_val = _detect_person_name(raw_tid, crop)
                    if person_name:
                        assign_name(tid, person_name, t, sim_score=score_val)
                        if sim_note:
                            log(t, tid, 'SCORE', sim_note)
                        tid = alias_to_tid.get(tid, tid)
                        rec = records[tid]

                # ---- door-line in/out crossing logic ----
                prev_side = rec.get('prev_side', door_side)
                previous_side_state, current_side_state = update_door_side_state(rec, door_side)
                can_cross = (now_s - rec.get('last_cross_t', -1e9)) >= CROSS_COOLDOWN_SEC
                inferred_exit = update_exit_tracking(rec, prev_side, door_side, near_door)
                crossing_in = is_confirmed_entry(previous_side_state,current_side_state,near_door,prev_side,door_side,)
                crossing_out = near_door and (
                    (previous_side_state > 0 and current_side_state < 0) or inferred_exit
                )

                if DEBUG_DOOR and (
                    near_door or previous_side_state != current_side_state):
                    print(
                        f"[{t}] DBG tid={tid} st={rec['status']} side={door_side:.1f} "
                        f"seg={seg_dist:.0f} st_chg={previous_side_state}->{current_side_state} "
                        f"near={near_door} inf_out={inferred_exit} can_x={can_cross} "
                        f"in={crossing_in} out={crossing_out}"
                    )

                if crossing_in and can_cross and rec['status'] in ('unconfirmed', 'left', 'missing'):
                    person_name = names.get(tid)
                    old_tid = person_to_tid.get(person_name) if person_name else None
                    if (
                        person_name
                        and old_tid is not None
                        and old_tid != tid
                        and old_tid in records
                        and (frame_no - records[old_tid].get('last_seen', -1)) >= 2
                    ):
                        tid = reassign_to_old_id(raw_tid, old_tid, person_name, t, now_s)
                        rec = records[tid]
                    elif person_name:
                        assign_name(tid, person_name, t)
                        tid = alias_to_tid.get(tid, tid)
                        rec = records[tid]
                        rec.update(
                            status='inside',
                            left='',
                            entered=t,
                            entry_type='door (old ID)' if old_tid == tid else 'door (new ID)',
                            last_cross_t=now_s,
                            dead=False,
                            exited_door=False,
                            exit_approach=False,
                            exit_origin_side=None,
                        )
                    else:
                        if rec['status'] in ('unconfirmed', 'ignored', 'left') or tid in alias_to_tid.values():
                            tid = alloc_new_tid()
                            alias_to_tid[raw_tid] = tid
                            records[tid] = dict(
                                born_at=rec['born_at'],
                                seen_t=now_s,
                                born_near=True,
                                min_d=min(rec['min_d'], seg_dist),
                                max_d=max(rec['max_d'], seg_dist),
                                prev_d=seg_dist,
                                prev_side=door_side,
                                entry_origin_side=door_side,
                                door_side_state=current_side_state,
                                door_side_candidate=None,
                                door_side_candidate_frames=0,
                                initial=False,
                                status='inside',
                                entry_type='door (new ID)',
                                entered=t,
                                left='',
                                last_seen=frame_no,
                                last_pos=foot,
                                last_cross_t=now_s,
                                dead=False,
                                exited_door=False,
                                exit_approach=False,
                                exit_origin_side=None,
                            )
                            rec = records[tid]
                        else:
                            rec.update(
                                status='inside',
                                left='',
                                entered=t,
                                entry_type='door (new ID)',
                                last_cross_t=now_s,
                                dead=False,
                                exited_door=False,
                                exit_approach=False,
                                exit_origin_side=None,
                            )

                    rec['status'] = 'inside'
                    rec['dead'] = False
                    rec['last_cross_t'] = now_s
                    n_in += 1
                    log(t, tid, 'ENTERED', f"({person_name or 'new ID'})")

                elif crossing_out and can_cross and rec['status'] in ('inside', 'missing','unconfirmed'):
                    rec.update(
                        status='left',
                        left=t,
                        last_cross_t=now_s,
                        dead=False,
                        exited_door=True,
                        exit_approach=False,
                        exit_origin_side=None,
                    )
                    n_out += 1
                    log(t, tid, 'LEFT', '(crossed door line)')
                    pname = names.pop(tid, None)
                    if pname and person_to_tid.get(pname) == tid:
                        person_to_tid.pop(pname, None)
                    if fid:
                        fid.reset(raw_tid)
                        fid.reset(tid)

                if was_missing and rec['status'] == 'missing':
                    rec['status'] = 'inside'

                rec['seen_t'] = now_s
                rec['last_seen'] = frame_no
                rec['last_pos'] = foot
                rec['min_d'] = min(rec['min_d'], seg_dist)
                rec['max_d'] = max(rec['max_d'], seg_dist)
                rec['dead'] = False
                rec['prev_d'] = seg_dist
                rec['prev_side'] = door_side

                if tid in names:
                    attendance[names[tid]]['last'] = t

                total_z_sec = sum(zone_sec_by_id[tid].values())
                color = (0, 255, 0) if rec['status'] == 'inside' else (0, 255, 255)
                base_label = f"{names[tid]} #{tid}" if tid in names else f"ID {tid}"
                if active_dwell:
                    z_parts = [f"{zn}:{fmt_duration(zone_sec_by_id[tid][zn])}" for zn in active_dwell]
                    label = f"{base_label} [{', '.join(z_parts)}]"
                elif total_z_sec > 0:
                    label = f"{base_label} [Total:{fmt_duration(total_z_sec)}]"
                else:
                    label = base_label
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    img,
                    label,
                    (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
                cv2.circle(img, foot, 4, (255, 0, 255), -1)

        # ---- lost / doorway-disappeared tracks ----
        for tid, rec in records.items():
            if rec['status'] != 'inside' or rec['dead']:
                continue

            unseen_sec = now_s - rec['seen_t']
            last_side, last_seg_dist = nearest_door_line_metrics(
                rec['last_pos'], DOOR_LINES, sign=DOOR_LINE_SIGN
            )
            vanished_at_door = (
                last_seg_dist <= LINE_PROXIMITY_PX
                and last_side <= EXIT_DISAPPEAR_SIDE_MAX
            )

            if vanished_at_door and unseen_sec >= EXIT_DISAPPEAR_SEC:
                rec.update(
                    status='left',
                    left=t,
                    last_cross_t=now_s,
                    dead=False,
                    exited_door=True,
                    exit_approach=False,
                    exit_origin_side=None,
                )
                n_out += 1
                log(t, tid, 'LEFT', f"(disappeared at door, dist={last_seg_dist:.0f}px, side={last_side:.0f}px)")
                pname = names.pop(tid, None)
                if pname and person_to_tid.get(pname) == tid:
                    person_to_tid.pop(pname, None)
                if fid:
                    fid.reset(tid)
                    for raw_k, mapped_v in list(alias_to_tid.items()):
                        if mapped_v == tid:
                            fid.reset(raw_k)

            elif unseen_sec > LOST_SECONDS:
                rec['dead'] = True
                rec['status'] = 'missing'
                log(t, tid, 'LOST', '(not counted without a confirmed door crossing)')

        n_inside = sum(1 for x in records.values() if x['status'] == 'inside')
        n_visible = sum(1 for x in records.values() if x['last_seen'] == frame_no)

        for a, b in DOOR_LINES:
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 0, 255), 3)
        for zname, poly in DWELL_ZONES.items():
            cv2.polylines(img, [poly], True, (255, 160, 0), 2)
            cv2.putText(img, zname, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 160, 0), 2)

        named_list = ", ".join(
            k[0] if isinstance(k, (tuple, list)) and k else str(k)
            for k in attendance.keys()
        ) if attendance else "none"
        cv2.putText(
            img,
            f"Entered: {n_in}  Left: {n_out}  Inside: {n_inside}  Visible: {n_visible}  Named: {len(attendance)}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            img,
            f"Time: {t}  |  Names: {named_list}",
            (10, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.imshow("Attendance", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

    # ================= reports =================
    dwell_names = list(DWELL_ZONES.keys())
    with open(os.path.join(SCRIPT_DIR, 'tracks.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(
            ['id', 'name', 'status', 'how_entered', 'time_entered', 'time_left', 'total_zone_seconds']
            + [f"{zn}_seconds" for zn in dwell_names]
        )
        for tid, rec in sorted(records.items()):
            if rec['status'] in ('inside', 'left', 'merged', 'reassigned'):
                per_z = [round(zone_sec_by_id[tid][zn], 2) for zn in dwell_names]
                tot_z = round(sum(per_z), 2)
                w.writerow([
                    tid,
                    names.get(tid, ''),
                    rec['status'],
                    rec['entry_type'],
                    rec['entered'],
                    rec['left'],
                    tot_z,
                    *per_z,
                ])

    with open(os.path.join(SCRIPT_DIR, 'events.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time', 'id', 'name', 'event', 'note'])
        w.writerows(events)

    if fid:
        with open(os.path.join(SCRIPT_DIR, 'attendance_by_name.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(
                ['name', 'attendance', 'first_seen', 'last_seen', 'in_room_at_end', 'total_zone_seconds']
                + [f"{zn}_seconds" for zn in dwell_names]
            )
            for person in fid.people:
                a = attendance.get(person)
                in_room = any(
                    names.get(tid) == person and rec['status'] == 'inside'
                    for tid, rec in records.items()
                )
                per_z = [round(zone_sec_by_name[person][zn], 2) for zn in dwell_names]
                tot_z = round(sum(per_z), 2)
                w.writerow([
                    person,
                    'present' if a else 'absent',
                    a['first'] if a else '',
                    a['last'] if a else '',
                    'yes' if in_room else ('no' if a else ''),
                    tot_z,
                    *per_z,
                ])
    print("Saved tracks.csv, events.csv" + (", attendance_by_name.csv" if fid else ""))


if __name__ == '__main__':
    main(tracker_file='custom_bytetrack.yaml')