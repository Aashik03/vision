"""people tracking + door in/out + named attendance + multi-zone dwell time.

Needs faceid.py next to it and enrolled photos in faces/ (see enroll.py).
Set USE_FACES = False to run without face recognition.
"""
from collections import defaultdict
from datetime import datetime
import csv
import json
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
# Camera URL: set it once in your shell so the password is not stored in code:
INPUT = os.environ.get('CAM_URL', 'room.mp4')   # video file or RTSP URL
ZONES_FILE = 'zones.json'
REDRAW = True                 # True = draw door & time-spent zones on startup

USE_FACES = True
RECOG_EVERY = 4               # check unnamed tracks every N frames
REVERIFY_EVERY = 12           # re-check named tracks every N frames to catch ID switches

MARGIN = 100                  # px tolerance around the door zone
MIN_AGE_SEC = 1.8             # seconds a track must live before it is trusted
LOST_SECONDS = 18.0           # seconds unseen before a person counts as gone (avoid brief pauses)
START_GRACE_SEC = 8.0         # people seen in the first N seconds are "already inside"

FACE_THRESH = 0.50            # higher = fewer wrong names
FACE_VOTES = 3                # matching frames needed in window before a name sticks

YOLO_MODEL = 'yolo26n.pt'     # 'yolov8s.pt' is faster if latency spikes
IMGSZ = 960

DOOR_ZONES = []               # list[np.ndarray]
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


# ================= zone picker (mouse) =================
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
    """Draw multiple DOOR zones (red) first, then multiple TIME-SPENT zones (blue)."""
    cap = cv2.VideoCapture(video)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("Could not read the first frame")
    h, w = frame.shape[:2]
    scale = min(1.0, 1280 / w, 720 / h)
    base = cv2.resize(frame, None, fx=scale, fy=scale)

    print("Draw 1 or more DOOR zones (R-click/N to finish each zone, Enter when done)...")
    door_raw = _collect_polygon_pass(
        base,
        "1. Draw DOOR zones (red)",
        (0, 0, 255),
        "DOOR | L-click: pt, R-click/N: new zone, U: undo, C: clear, Enter: next",
        named=False,
    )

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

    door_out = [unscale_pts(z) for z in door_raw]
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

    return {"door": door_out, "dwell": dwell_out}


def load_zones(video):
    if os.path.exists(ZONES_FILE) and not REDRAW:
        with open(ZONES_FILE) as f:
            data = json.load(f)
    else:
        data = pick_zones(video)
        with open(ZONES_FILE, 'w') as f:
            json.dump(data, f, indent=2)

    if isinstance(data, list):
        door_pts = data
        dwell_map = {f"Zone_{i + 1}": np.array(z, np.int32) for i, z in enumerate(data)}
        return [np.array(z, np.int32) for z in door_pts], dwell_map

    door_pts = [np.array(z, np.int32) for z in data.get("door", [])]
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

    return door_pts, dwell_map


# ================= door & zone logic =================
def max_zone_dist(pt, zones):
    """>=0 inside a zone, <0 outside (negative = distance to nearest zone edge)."""
    if not zones:
        return -1e9
    p = (float(pt[0]), float(pt[1]))
    return max(cv2.pointPolygonTest(z, p, True) for z in zones)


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


def main(tracker_file='botsort.yaml'):
    global DOOR_ZONES, DWELL_ZONES
    DOOR_ZONES, DWELL_ZONES = load_zones(INPUT)
    print(f"Loaded {len(DOOR_ZONES)} door zone(s) and {len(DWELL_ZONES)} time-spent zone(s).")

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
    names = {}                                            # track id -> person name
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

    def assign_name(tid, new_name, t):
        """Bind/update track name and transfer any accumulated per-zone dwell time cleanly."""
        old_name = names.get(tid)
        if old_name == new_name:
            return
        id_zones = zone_sec_by_id[tid]
        if old_name:
            for zname, sec in id_zones.items():
                if sec > 0:
                    zone_sec_by_name[old_name][zname] = max(0.0, zone_sec_by_name[old_name][zname] - sec)
        names[tid] = new_name
        for zname, sec in id_zones.items():
            if sec > 0:
                zone_sec_by_name[new_name][zname] += sec
        attendance.setdefault(new_name, {'first': t, 'last': t})

        for oid, orec in records.items():
            if oid != tid and names.get(oid) == new_name and orec['status'] == 'inside':
                if orec['last_seen'] < frame_no:
                    names.pop(oid, None)
                    if fid:
                        fid.reset_track(oid)
                    orec['status'] = 'merged'
                    log(t, tid, 'MERGED', f"(replaced stale ID {oid} for {new_name})")

        log(t, tid, 'RECOGNIZED', f"(was {old_name})" if old_name else "")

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
            for (x1, y1, x2, y2), tid in zip(xyxy, ids):
                x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
                foot = ((x1 + x2) // 2, y2)
                d = max_zone_dist(foot, DOOR_ZONES)
                active_dwell = matching_dwell_zones(foot, DWELL_ZONES)

                rec = records.get(tid)
                if rec is None:
                    initial = (now_s - t0) <= START_GRACE_SEC
                    rec = dict(
                        born_at=now_s,
                        seen_t=now_s,
                        born_near=(d >= -MARGIN),
                        min_d=d,
                        max_d=d,
                        initial=initial,
                        status='unconfirmed',
                        entry_type='',
                        entered='',
                        left='',
                        last_seen=frame_no,
                        last_pos=foot,
                        dead=False,
                    )
                    records[tid] = rec
                    if not initial:
                        print(
                            f"[{t}] NEW ID {tid} at {foot}, distance to door {-d:.0f}px "
                            f"-> {'near door' if rec['born_near'] else 'FAR from door'}"
                        )

                # Accumulate time spent inside each matching TIME-SPENT polygon zone
                if active_dwell and dt > 0:
                    for zname in active_dwell:
                        zone_sec_by_id[tid][zname] += dt
                        if tid in names:
                            zone_sec_by_name[names[tid]][zname] += dt

                # If a track previously marked 'left' re-appears near the door, reset identity & count entry
                if rec['status'] == 'left' and d >= -MARGIN:
                    names.pop(tid, None)
                    if fid:
                        fid.reset_track(tid)
                    rec.update(
                        status='inside',
                        left='',
                        entered=t,
                        entry_type='returned (same ID)',
                        dead=False,
                    )
                    n_in += 1
                    log(t, tid, 'ENTERED', '(same ID returned)')

                rec['seen_t'] = now_s
                rec['last_seen'] = frame_no
                rec['last_pos'] = foot
                rec['min_d'] = min(rec['min_d'], d)
                rec['max_d'] = max(rec['max_d'], d)
                rec['dead'] = False

                # ---- face recognition & periodic re-verification ----
                should_check = fid is not None and (
                    (tid not in names and frame_no % RECOG_EVERY == 0)
                    or (tid in names and frame_no % REVERIFY_EVERY == 0)
                )
                if should_check and x2 > x1 and y2 > y1:
                    crop = img[y1:y2, x1:x2]
                    voted = fid.vote(tid, crop)
                    if voted:
                        assign_name(tid, voted, t)

                if tid in names:
                    attendance[names[tid]]['last'] = t

                # ---- door entry logic ----
                if rec['status'] == 'unconfirmed' and (now_s - rec['born_at']) >= MIN_AGE_SEC:
                    moved_inward = (d - rec['min_d']) >= 25 or d >= 0
                    if rec['initial']:
                        rec.update(status='inside', entry_type='present at start', entered=t)
                    elif d >= -MARGIN and moved_inward:
                        rec.update(status='inside', entry_type='door', entered=t)
                        n_in += 1
                        log(t, tid, 'ENTERED')
                    else:
                        rec['status'] = 'ignored'
                        print(
                            f"[{t}] ID {tid} ignored: d={d:.0f}px, min_d={rec['min_d']:.0f}px, "
                            f"max_d={rec['max_d']:.0f}px"
                        )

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

        # ---- lost tracks ----
        for tid, rec in records.items():
            if (
                rec['status'] == 'inside'
                and not rec['dead']
                and (now_s - rec['seen_t']) > LOST_SECONDS
            ):
                rec['dead'] = True
                d = max_zone_dist(rec['last_pos'], DOOR_ZONES)
                if d >= -MARGIN:
                    rec.update(status='left', left=t)
                    names.pop(tid, None)
                    if fid:
                        fid.reset_track(tid)
                    n_out += 1
                    log(t, tid, 'LEFT')
                else:
                    print(
                        f"[{t}] ID {tid} lost {-d:.0f}px from the door -> not counted "
                        f"as left (occlusion or ID switch?)"
                    )

        n_inside = sum(1 for x in records.values() if x['status'] == 'inside')
        n_visible = sum(1 for x in records.values() if x['last_seen'] == frame_no)
        if DOOR_ZONES:
            cv2.polylines(img, DOOR_ZONES, True, (0, 0, 255), 2)
        for zname, poly in DWELL_ZONES.items():
            cv2.polylines(img, [poly], True, (255, 160, 0), 2)
            cv2.putText(img, zname, tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 160, 0), 2)

        cv2.putText(
            img,
            f"Entered: {n_in}  Left: {n_out}  Inside: {n_inside}  Visible: {n_visible}  Named: {len(attendance)}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2,
        )
        cv2.imshow("Attendance", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

    # ================= reports =================
    dwell_names = list(DWELL_ZONES.keys())
    with open('tracks.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(
            ['id', 'name', 'status', 'how_entered', 'time_entered', 'time_left', 'total_zone_seconds']
            + [f"{zn}_seconds" for zn in dwell_names]
        )
        for tid, rec in sorted(records.items()):
            if rec['status'] in ('inside', 'left', 'merged'):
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

    with open('events.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['time', 'id', 'name', 'event', 'note'])
        w.writerows(events)

    if fid:
        with open('attendance_by_name.csv', 'w', newline='') as f:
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
    main(tracker_file='botsort.yaml')