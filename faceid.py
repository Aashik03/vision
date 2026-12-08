import os
import warnings
import cv2
import numpy as np
from collections import defaultdict

warnings.filterwarnings('ignore', category=FutureWarning)   # insightface 'estimate' noise

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

# models are stored next to this file (keeps them off a full C: drive)
MODEL_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'insightface_data')


def get_app(det_size=(640, 640)):
    import onnxruntime as ort
    from insightface.app import FaceAnalysis
    cuda = 'CUDAExecutionProvider' in ort.get_available_providers()
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if cuda else ['CPUExecutionProvider']
    app = FaceAnalysis(name='buffalo_l', root=MODEL_ROOT, providers=providers,
                       allowed_modules=['detection', 'recognition'])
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
    def __init__(self, db='faces', thresh=0.50, margin=0.05, votes_needed=2, strong=0.65):
        """
        thresh        minimum cosine similarity to accept a match
        margin        best person must beat the second-best person by this much
        votes_needed  matching frames needed before a track gets a name ...
        strong        ... unless a single match is at least this similar
        """
        os.makedirs(db, exist_ok=True)
        self.db, self.thresh, self.margin = db, thresh, margin
        self.votes_needed, self.strong = votes_needed, strong
        self.app = get_app()
        self.votes = defaultdict(list)          # track id -> [(name, score)]
        self.stats = defaultdict(int)           # why attempts succeed/fail (printed in the status line)
        self.embs, self.labels = self._load_gallery()
        if len(self.labels) == 0:
            raise RuntimeError("No enrolled faces found. Run enroll.py first, e.g.\n"
                               "  python enroll.py capture --name Ram")
        self.people = sorted(set(self.labels))
        print(f"Face DB ready: {len(self.people)} people, {len(self.labels)} photos")

    # ---------- gallery ----------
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

    # ---------- matching ----------
    def identify(self, emb):
        """Return (name, score) or None. Score per person = best of their photos."""
        sims = self.embs @ emb
        best = {}
        for s, l in zip(sims, self.labels):
            best[l] = max(best.get(l, -1.0), float(s))
        ranked = sorted(best.items(), key=lambda x: -x[1])
        if not ranked or ranked[0][1] < self.thresh:
            return None
        if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < self.margin:
            return None                      # ambiguous between two people
        return ranked[0]

    def vote(self, tid, person_crop):
        """Look at the head area of one person crop.
        Returns (name, score) once confident, otherwise None."""
        self.stats['tried'] += 1
        if person_crop is None or person_crop.size == 0:
            return None
        h, w = person_crop.shape[:2]
        head = person_crop[:int(h * 0.45)]
        if head.size == 0:
            return None
        scale = min(4.0, max(1.0, 200.0 / max(w, 1)))       # upscale small heads
        if scale > 1.0:
            head = cv2.resize(head, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        faces = self.app.get(head)
        if not faces:
            self.stats['no_face'] += 1       # no face visible (looking down / turned away)
            return None
        f = max(faces, key=lambda x: x.det_score)
        if f.det_score < 0.6 or (f.bbox[2] - f.bbox[0]) / scale < 30:
            self.stats['low_quality'] += 1   # face too small / uncertain to trust
            return None
        hit = self.identify(f.normed_embedding)
        if hit is None:
            self.stats['no_match'] += 1      # a clear face, but nobody enrolled matches it
            return None
        self.stats['matched'] += 1
        name, score = hit
        self.votes[tid].append((name, score))
        mine = [s for n, s in self.votes[tid] if n == name]
        if score >= self.strong or len(mine) >= self.votes_needed:
            return name, round(float(max(mine)), 2)
        return None

    def reset(self, tid):
        """Forget the votes of a track (used when its name was rejected or taken away)."""
        self.votes.pop(tid, None)
