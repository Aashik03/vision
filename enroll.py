"""enroll.py - add people to the face database.

  python enroll.py capture --name Ram                  # webcam, SPACE saves a photo
  python enroll.py capture --name Ram --source rtsp://user:pass@ip/stream
  python enroll.py import  --name Ram --folder C:\\photos\\ram
  python enroll.py video   --name Ram --source room.mp4  # pick faces from CCTV footage
  python enroll.py live    --source rtsp://user:pass@ip/stream --match --auto-new
  python enroll.py live    --source rtsp://user:pass@ip/stream --name Ram
  python enroll.py list
  python enroll.py remove  --name Ram

Aim for 8-15 photos per person: different angles, lighting, with/without glasses.
Photos from the SAME camera used for recognition work best.
Only enroll people who have given consent.
"""
import argparse
import math
import os
import shutil
import time
import cv2
import numpy as np
from faceid import get_app, IMG_EXT

DB = 'faces'


def person_dir(name):
    d = os.path.join(DB, name)
    os.makedirs(d, exist_ok=True)
    return d


def new_file(d):
    return os.path.join(d, f"{int(time.time() * 1000)}.jpg")


def count_photos(d):
    return sum(1 for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def invalidate_cache():
    cache_path = os.path.join(DB, "_cache.npz")
    if os.path.exists(cache_path):
        try:
            os.remove(cache_path)
        except OSError:
            pass


def _sharpness_var(gray_crop: np.ndarray) -> float:
    if gray_crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())


def _center_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0 else arr


def _build_gallery_prototypes(app) -> dict[str, np.ndarray]:
    prototypes: dict[str, np.ndarray] = {}
    if not os.path.isdir(DB):
        return prototypes

    for person in sorted(os.listdir(DB)):
        if person.startswith("_"):
            continue
        pdir = os.path.join(DB, person)
        if not os.path.isdir(pdir):
            continue

        embs: list[np.ndarray] = []
        for fname in sorted(os.listdir(pdir)):
            if not fname.lower().endswith(IMG_EXT):
                continue
            img = cv2.imread(os.path.join(pdir, fname))
            if img is None:
                continue
            fcs = app.get(img)
            if len(fcs) == 1 and getattr(fcs[0], "normed_embedding", None) is not None:
                embs.append(_normalize(fcs[0].normed_embedding))

        if embs:
            prototypes[person] = _normalize(np.mean(np.stack(embs, axis=0), axis=0))

    return prototypes


def _match_person(fc, prototypes: dict[str, np.ndarray], thresh: float) -> tuple[str | None, float]:
    emb = getattr(fc, "normed_embedding", None)
    if emb is None or not prototypes:
        return None, 0.0
    vec = _normalize(emb)

    best_name, best_score = None, -1.0
    for name, proto in prototypes.items():
        score = float(np.dot(vec, proto))
        if score > best_score:
            best_score = score
            best_name = name

    if best_name is not None and best_score >= thresh:
        return best_name, best_score
    return None, best_score


def _next_new_person_name(prefix: str = "NewPerson") -> str:
    os.makedirs(DB, exist_ok=True)
    existing = set(os.listdir(DB))
    idx = 1
    while f"{prefix}_{idx:02d}" in existing:
        idx += 1
    return f"{prefix}_{idx:02d}"


# ---------- webcam / RTSP capture ----------
def cmd_capture(a):
    app = get_app()
    src = int(a.source) if str(a.source).isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {a.source}")
    d = person_dir(a.name)
    print(f"Capturing for '{a.name}'. SPACE = save photo, Q = quit.")
    print("Tip: slowly turn your head left/right/up/down, vary the distance.")
    msg, msg_until = "", 0
    saved_any = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        faces = app.get(frame)
        view = frame.copy()
        for fc in faces:
            x1, y1, x2, y2 = map(int, fc.bbox)
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if time.time() < msg_until:
            cv2.putText(view, msg, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(view, f"{a.name}: {count_photos(d)} photos | faces in frame: {len(faces)} "
                          f"| SPACE save, Q quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Enroll", view)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord('q'), 27):
            break
        if k == 32:
            if len(faces) == 1:
                cv2.imwrite(new_file(d), frame)
                saved_any = True
                msg, msg_until = "Saved", time.time() + 1
            elif len(faces) == 0:
                msg, msg_until = "No face detected - not saved", time.time() + 1.5
            else:
                msg, msg_until = "More than one face - only one person please", time.time() + 1.5
    cap.release()
    cv2.destroyAllWindows()
    if saved_any:
        invalidate_cache()
    print(f"{a.name} now has {count_photos(d)} photos")


# ---------- import from a folder ----------
def cmd_import(a):
    app = get_app()
    d = person_dir(a.name)
    ok_n = bad_n = 0
    for f in sorted(os.listdir(a.folder)):
        if not f.lower().endswith(IMG_EXT):
            continue
        img = cv2.imread(os.path.join(a.folder, f))
        faces = app.get(img) if img is not None else []
        if len(faces) == 1:
            shutil.copy(os.path.join(a.folder, f), new_file(d).replace('.jpg', os.path.splitext(f)[1]))
            time.sleep(0.002)
            ok_n += 1
        else:
            bad_n += 1
            print(f"  skipped {f}: {len(faces)} faces found (need exactly 1)")
    if ok_n > 0:
        invalidate_cache()
    print(f"Imported {ok_n} photos for {a.name}, skipped {bad_n}. Total: {count_photos(d)}")


# ---------- pick faces from CCTV footage ----------
def cmd_video(a):
    app = get_app(det_size=(1280, 1280))
    cap = cv2.VideoCapture(a.source)
    d = person_dir(a.name)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10 ** 9
    idx, step = 0, a.step
    saved_any = False
    print(f"Enrolling '{a.name}'. Faces are numbered on screen.")
    print("Press the face's number (1-9) to save it | D = next frame | A = previous | Q = quit")
    while 0 <= idx < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        faces = sorted(app.get(frame), key=lambda x: x.bbox[0])
        view = frame.copy()
        for i, fc in enumerate(faces[:9]):
            x1, y1, x2, y2 = map(int, fc.bbox)
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(view, str(i + 1), (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        h, w = view.shape[:2]
        s = min(1.0, 1280 / w, 720 / h)
        shown = cv2.resize(view, None, fx=s, fy=s) if s < 1 else view
        cv2.putText(shown, f"frame {idx} | {a.name}: {count_photos(d)} photos | faces: {len(faces)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("Pick face", shown)
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k in (ord('q'), 27):
                cap.release()
                cv2.destroyAllWindows()
                if saved_any:
                    invalidate_cache()
                print(f"{a.name} now has {count_photos(d)} photos")
                return
            if k in (ord('d'), 32):
                idx += step
                break
            if k == ord('a'):
                idx = max(0, idx - step)
                break
            if ord('1') <= k <= ord('9'):
                n = k - ord('1')
                if n < len(faces):
                    x1, y1, x2, y2 = faces[n].bbox
                    bw, bh = x2 - x1, y2 - y1
                    m = 0.6
                    cx1, cy1 = int(max(0, x1 - m * bw)), int(max(0, y1 - m * bh))
                    cx2, cy2 = int(min(w, x2 + m * bw)), int(min(h, y2 + m * bh))
                    crop = frame[cy1:cy2, cx1:cx2]
                    if app.get(crop):
                        cv2.imwrite(new_file(d), crop)
                        saved_any = True
                        print(f"saved face {n + 1} (total {count_photos(d)})")
                    else:
                        print("crop did not re-detect as a face - not saved")
    cap.release()
    cv2.destroyAllWindows()
    if saved_any:
        invalidate_cache()
    print(f"{a.name} now has {count_photos(d)} photos")


# ---------- live CCTV auto-append + add new people ----------
def cmd_live(a):
    if not a.name and not a.match and not a.auto_new:
        raise SystemExit(
            "Pass --name <Person> to append to one person, --match to append to existing folders, "
            "or --auto-new to create folders for unseen faces."
        )

    app = get_app(det_size=(a.det_size, a.det_size))
    prototypes = _build_gallery_prototypes(app) if (a.match or a.auto_new) else {}
    # Session prototypes track newly created people during this live run
    session_protos: dict[str, np.ndarray] = {}

    if a.name:
        person_dir(a.name)

    src = int(a.source) if str(a.source).isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if isinstance(src, str) and src.startswith("rtsp://"):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {a.source}")

    last_sample = 0.0
    sample_interval = 1.0 / max(0.2, a.fps)
    recent_saves: list[tuple[float, float, float]] = []
    latest_frame = None
    latest_faces = []
    latest_labels: list[str] = []
    saved_total = 0
    new_people_count = 0
    wrote_any = False

    def _make_crop(frame_img, bbox, frame_w, frame_h):
        x1, y1, x2, y2 = bbox
        bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
        mx1 = int(max(0, x1 - a.margin * bw))
        my1 = int(max(0, y1 - a.margin * bh))
        mx2 = int(min(frame_w, x2 + a.margin * bw))
        my2 = int(min(frame_h, y2 + a.margin * bh))
        if mx2 <= mx1 or my2 <= my1:
            return None
        return frame_img[my1:my2, mx1:mx2]

    def _register_new_person(fc, crop_img, custom_name: str | None = None):
        nonlocal new_people_count, wrote_any, saved_total
        folder_name = custom_name.strip() if custom_name else _next_new_person_name(a.new_prefix)
        dest = person_dir(folder_name)
        cv2.imwrite(new_file(dest), crop_img)
        emb = getattr(fc, "normed_embedding", None)
        if emb is not None:
            session_protos[folder_name] = _normalize(emb)
            prototypes[folder_name] = _normalize(emb)
        new_people_count += 1
        saved_total += 1
        wrote_any = True
        print(f"[NEW] Added '{folder_name}' with 1st photo -> {dest}")
        return folder_name

    print(f"Live CCTV enrollment started from '{a.source}'.")
    if a.show:
        print("Keys: Q/ESC = quit | N = enroll largest face as a new person")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(1.0)
            continue

        now = time.monotonic()
        h, w = frame.shape[:2]
        latest_frame = frame

        if (now - last_sample) >= sample_interval:
            last_sample = now
            faces = app.get(frame)
            latest_faces = faces
            latest_labels = []
            recent_saves = [item for item in recent_saves if (now - item[2]) < a.cooldown]

            combined_protos = {**prototypes, **session_protos}

            for fc in faces:
                det_score = float(getattr(fc, "det_score", 1.0))
                if det_score < a.min_score:
                    latest_labels.append("low_det")
                    continue

                x1, y1, x2, y2 = fc.bbox
                bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
                if bw < a.min_face or bh < a.min_face:
                    latest_labels.append("small")
                    continue

                matched_name: str | None = a.name
                score = 1.0
                if not a.name and (a.match or a.auto_new):
                    matched_name, score = _match_person(fc, combined_protos, a.sim_thresh)

                latest_labels.append(
                    f"{matched_name} ({score:.2f})" if matched_name else f"new/unknown ({score:.2f})"
                )

                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                if any(_center_dist((cx, cy), (rx, ry)) < a.min_face for rx, ry, _ in recent_saves):
                    continue

                crop = _make_crop(frame, fc.bbox, w, h)
                if crop is None:
                    continue

                gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                if _sharpness_var(gray_crop) < a.min_sharpness:
                    continue

                if matched_name is not None:
                    dest = person_dir(matched_name)
                    if a.max_per_person > 0 and count_photos(dest) >= a.max_per_person:
                        continue
                    cv2.imwrite(new_file(dest), crop)
                    recent_saves.append((cx, cy, now))
                    saved_total += 1
                    wrote_any = True
                elif a.auto_new and (a.max_new_people <= 0 or new_people_count < a.max_new_people):
                    _register_new_person(fc, crop)
                    recent_saves.append((cx, cy, now))

        if a.show:
            view = frame.copy()
            for idx_f, fc in enumerate(latest_faces):
                fx1, fy1, fx2, fy2 = map(int, fc.bbox)
                cv2.rectangle(view, (fx1, fy1), (fx2, fy2), (0, 255, 0), 2)
                lbl = latest_labels[idx_f] if idx_f < len(latest_labels) else ""
                if lbl:
                    cv2.putText(
                        view,
                        lbl,
                        (fx1, max(18, fy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                    )

            s = min(1.0, 1280 / w, 720 / h)
            shown = cv2.resize(view, None, fx=s, fy=s) if s < 1 else view
            mode_str = a.name or ("match+auto-new" if (a.match and a.auto_new) else ("match" if a.match else "auto-new"))
            cv2.putText(
                shown,
                f"Mode: {mode_str} | Saved: {saved_total} | New people: {new_people_count} | N=new, Q=quit",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Live CCTV Enroll", shown)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("n") and latest_frame is not None and latest_faces:
                largest_fc = max(
                    latest_faces,
                    key=lambda f: max(0.0, f.bbox[2] - f.bbox[0]) * max(0.0, f.bbox[3] - f.bbox[1]),
                )
                crop = _make_crop(latest_frame, largest_fc.bbox, w, h)
                if crop is not None:
                    cv2.destroyAllWindows()
                    typed_name = input("Enter name for new person (blank for auto name): ").strip()
                    _register_new_person(largest_fc, crop, typed_name or None)
                    last_sample = 0.0

    cap.release()
    if a.show:
        cv2.destroyAllWindows()
    if wrote_any:
        invalidate_cache()
        print("Cleared faces/_cache.npz so embeddings refresh on next run.")
    print(f"Done. Total photos saved: {saved_total}, new people added: {new_people_count}.")


# ---------- list / remove ----------
def cmd_list(a):
    if not os.path.isdir(DB):
        print("No faces/ folder yet.")
        return
    for p in sorted(os.listdir(DB)):
        pd = os.path.join(DB, p)
        if os.path.isdir(pd):
            print(f"{p}: {count_photos(pd)} photos")


def cmd_remove(a):
    d = os.path.join(DB, a.name)
    if not os.path.isdir(d):
        raise SystemExit(f"No such person: {a.name}")
    if input(f"Delete {a.name} and all their photos? (y/N) ").lower() == 'y':
        shutil.rmtree(d)
        invalidate_cache()
        print("Removed.")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description="Manage the face database")
    sub = ap.add_subparsers(dest='cmd', required=True)

    c = sub.add_parser('capture')
    c.add_argument('--name', required=True)
    c.add_argument('--source', default='0', help="camera index or RTSP/video path")
    c.set_defaults(fn=cmd_capture)

    i = sub.add_parser('import')
    i.add_argument('--name', required=True)
    i.add_argument('--folder', required=True)
    i.set_defaults(fn=cmd_import)

    v = sub.add_parser('video')
    v.add_argument('--name', required=True)
    v.add_argument('--source', required=True)
    v.add_argument('--step', type=int, default=15, help="frames to skip per key press")
    v.set_defaults(fn=cmd_video)

    lv = sub.add_parser('live')
    lv.add_argument('--source', required=True, help="RTSP URL, video file, or camera index")
    lv.add_argument('--name', default=None, help="append directly to faces/<name>/")
    lv.add_argument('--match', action='store_true', help="match against existing folders in faces/")
    lv.add_argument('--auto-new', action='store_true', help="create new folders automatically for unseen faces")
    lv.add_argument('--new-prefix', default='NewPerson', help="prefix for auto-created person folders")
    lv.add_argument('--max-new-people', type=int, default=20, help="max auto-created people per run (0 = unlimited)")
    lv.add_argument('--sim-thresh', type=float, default=0.45, help="cosine similarity threshold")
    lv.add_argument('--max-per-person', type=int, default=30, help="cap total photos per folder (0 = unlimited)")
    lv.add_argument('--fps', type=float, default=2.0, help="sampling rate in frames per second")
    lv.add_argument('--det-size', type=int, default=1280, help="detector input resolution")
    lv.add_argument('--min-face', type=int, default=60, help="minimum face width/height in pixels")
    lv.add_argument('--min-score', type=float, default=0.6, help="minimum face detection confidence")
    lv.add_argument('--min-sharpness', type=float, default=60.0, help="Laplacian variance blur threshold")
    lv.add_argument('--cooldown', type=float, default=2.0, help="seconds before saving near same spot")
    lv.add_argument('--margin', type=float, default=0.6, help="padding ratio around face bbox")
    lv.add_argument('--no-show', dest='show', action='store_false', help="run headless without GUI window")
    lv.set_defaults(fn=cmd_live, show=True)

    sub.add_parser('list').set_defaults(fn=cmd_list)

    r = sub.add_parser('remove')
    r.add_argument('--name', required=True)
    r.set_defaults(fn=cmd_remove)

    args = ap.parse_args()
    args.fn(args)