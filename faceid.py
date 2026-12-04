"""faceid.py - face recognition engine (InsightFace).

Photos live in:  faces/<PersonName>/*.jpg
Embeddings are cached in faces/_cache.npz and rebuilt automatically
whenever photos are added, removed or changed.
"""
import os
import cv2
import numpy as np
from collections import defaultdict, deque
import onnxruntime as ort
from insightface.app import FaceAnalysis

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
MODEL_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'insightface_data')


def get_app(det_size=(480, 480)):
    """Create the InsightFace detector+recognizer (GPU if available)."""
    cuda = 'CUDAExecutionProvider' in ort.get_available_providers()
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if cuda else ['CPUExecutionProvider']
    app = FaceAnalysis(name='buffalo_l', root=MODEL_ROOT, providers=providers)
    app.prepare(ctx_id=0 if cuda else -1, det_size=det_size)
    return app


def _signature(db):
    items = []
    for p in sorted(os.listdir(db)):
        pd = os.path.join(db, p)
        if not os.path.isdir(pd):
            continue
        for f in sorted(os.listdir(pd)):
            if f.lower().endswith(IMG_EXT):
                st = os.stat(os.path.join(pd, f))
                items.append(f"{p}/{f}/{st.st_size}/{int(st.st_mtime)}")
    return "|".join(items)


class FaceID:
    def __init__(self, db='faces', thresh=0.50, margin=0.06, votes_needed=3, window=8):
        """
        thresh       minimum cosine similarity to accept a match
        margin       best match must beat the second-best person by this much
        votes_needed matching frames needed within the sliding window before a name sticks
        window       max recent face matches kept per track ID
        """
        os.makedirs(db, exist_ok=True)
        self.db = db
        self.thresh = thresh
        self.margin = margin
        self.votes_needed = votes_needed
        self.window = window
        self.app = get_app()
        self.votes = defaultdict(lambda: deque(maxlen=self.window))
        self.embs, self.labels = self._load_gallery()
        if len(self.labels) == 0:
            raise RuntimeError(
                "No enrolled faces found. Run enroll.py first, e.g.\n"
                "  python enroll.py capture --name Ram"
            )
        self.people = sorted(set(self.labels))
        print(f"Face DB ready: {len(self.people)} people, {len(self.labels)} photos")

    def reset_track(self, tid):
        """Clear accumulated face votes when a track leaves or is reassigned."""
        self.votes.pop(tid, None)

    def _load_gallery(self):
        cache = os.path.join(self.db, '_cache.npz')
        sig = _signature(self.db)
        if os.path.exists(cache):
            z = np.load(cache)
            if str(z['sig']) == sig:
                return z['embs'], [str(x) for x in z['labels']]

        embs, labels = [], []
        for person in sorted(os.listdir(self.db)):
            pd = os.path.join(self.db, person)
            if not os.path.isdir(pd):
                continue
            n = 0
            for f in sorted(os.listdir(pd)):
                if not f.lower().endswith(IMG_EXT):
                    continue
                img = cv2.imread(os.path.join(pd, f))
                faces = self.app.get(img) if img is not None else []
                if faces:
                    best = max(faces, key=lambda x: x.det_score)
                    embs.append(best.normed_embedding)
                    labels.append(person)
                    n += 1
                else:
                    print(f"  skipped (no face found): {person}/{f}")
            print(f"Enrolled {person}: {n} usable photos")
        embs = np.array(embs, dtype=np.float32) if embs else np.zeros((0, 512), np.float32)
        np.savez(cache, embs=embs, labels=np.array(labels), sig=np.array(sig))
        return embs, labels

    def identify(self, emb):
        """Return (name, score) or None. Score per person = best of their photos."""
        if len(self.labels) == 0:
            return None
        sims = self.embs @ emb
        best = {}
        for s, l in zip(sims, self.labels):
            best[l] = max(best.get(l, -1.0), float(s))
        ranked = sorted(best.items(), key=lambda x: -x[1])
        if not ranked or ranked[0][1] < self.thresh:
            return None
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < self.margin:
            return None
        return ranked[0]

    def vote(self, tid, person_crop):
        """Look at the head area of one person crop. Returns a name once confident."""
        if person_crop is None or person_crop.size == 0:
            return None
        h, w = person_crop.shape[:2]
        head = person_crop[:int(h * 0.45)]
        if head.size == 0:
            return None
        scale = min(3.0, max(1.0, 180.0 / max(w, 1)))
        if scale > 1.0:
            head = cv2.resize(head, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        faces = self.app.get(head)
        if not faces:
            return None
        f = max(faces, key=lambda x: x.det_score)
        hit = self.identify(f.normed_embedding)
        if hit is None:
            return None

        matched_name, score = hit
        dq = self.votes[tid]

        # If a strong match contradicts the current majority, reset window so swaps update faster
        if len(dq) >= 2:
            cur_top = max(set(dq), key=dq.count)
            if cur_top != matched_name and score >= self.thresh + 0.08:
                dq.clear()

        dq.append(matched_name)
        top = max(set(dq), key=dq.count)
        return top if dq.count(top) >= self.votes_needed else None

# export CAM_URL="rtsp://admin:123456@192.168.1.41:554/streaming/channels/101"
