"""enroll.py - add people to the face database.

  python enroll.py capture --name Ram                  # webcam, SPACE saves a photo
  python enroll.py capture --name Ram --source rtsp://user:pass@ip/stream
  python enroll.py import  --name Ram --folder C:\\photos\\ram
  python enroll.py video   --name Ram --source room.mp4  # pick faces from CCTV footage
  python enroll.py list
  python enroll.py remove  --name Ram

Aim for 8-15 photos per person: different angles, lighting, with/without glasses.
Photos from the SAME camera used for recognition work best.
Only enroll people who have given consent.
"""
import argparse
import os
import shutil
import time
import cv2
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
                msg, msg_until = "Saved", time.time() + 1
            elif len(faces) == 0:
                msg, msg_until = "No face detected - not saved", time.time() + 1.5
            else:
                msg, msg_until = "More than one face - only one person please", time.time() + 1.5
    cap.release()
    cv2.destroyAllWindows()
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
    print(f"Imported {ok_n} photos for {a.name}, skipped {bad_n}. Total: {count_photos(d)}")


# ---------- pick faces from CCTV footage ----------
def cmd_video(a):
    app = get_app(det_size=(1280, 1280))
    cap = cv2.VideoCapture(a.source)
    d = person_dir(a.name)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10 ** 9
    idx, step = 0, a.step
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
                    m = 0.6                                  # generous margin around the face
                    cx1, cy1 = int(max(0, x1 - m * bw)), int(max(0, y1 - m * bh))
                    cx2, cy2 = int(min(w, x2 + m * bw)), int(min(h, y2 + m * bh))
                    crop = frame[cy1:cy2, cx1:cx2]
                    if app.get(crop):
                        cv2.imwrite(new_file(d), crop)
                        print(f"saved face {n + 1} (total {count_photos(d)})")
                    else:
                        print("crop did not re-detect as a face - not saved")
    cap.release()
    cv2.destroyAllWindows()
    print(f"{a.name} now has {count_photos(d)} photos")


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

    sub.add_parser('list').set_defaults(fn=cmd_list)

    r = sub.add_parser('remove')
    r.add_argument('--name', required=True)
    r.set_defaults(fn=cmd_remove)

    args = ap.parse_args()
    args.fn(args)