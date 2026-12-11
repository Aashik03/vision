from collections import defaultdict, deque
import os
import warnings
import cv2
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MODEL_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "insightface_data")


def get_app(det_size=(320,320)):
    import onnxruntime as ort
    from insightface.app import FaceAnalysis

    cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if cuda
        else ["CPUExecutionProvider"]
    )
    app = FaceAnalysis(
        name="buffalo_l",
        root=MODEL_ROOT,
        providers=providers,
        allowed_modules=["detection", "recognition"],
    )
    app.prepare(ctx_id=-1 if cuda else -1, det_size=det_size)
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
    def __init__(
        self,
        db="faces",
        thresh=0.45,
        margin=0.04,
        votes_needed=2,
        strong=0.62,
        det_size=(640, 640),
    ):
        os.makedirs(db, exist_ok=True)
        self.db = db
        self.thresh = thresh
        self.margin = margin
        self.votes_needed = votes_needed
        self.strong = strong
        self.app = get_app(det_size=det_size)
        self.votes: dict[int, deque] = defaultdict(lambda: deque(maxlen=8))
        self.stats = defaultdict(int)
        self.embs, self.labels = self._load_gallery()
        if len(self.labels) == 0:
            raise RuntimeError(
                "No enrolled faces found. Run enroll.py first, e.g.\n"
                "  python enroll.py capture --name Ram"
            )
        self.people = sorted(set(self.labels))
        print(f"Face DB ready: {len(self.people)} people, {len(self.labels)} photos")

    def _load_gallery(self):
        cache = os.path.join(self.db, "_cache.npz")
        sig = _signature(self.db)
        if os.path.exists(cache):
            z = np.load(cache)
            if str(z["sig"]) == sig:
                return z["embs"], [str(x) for x in z["labels"]]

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
        embs = np.array(embs, dtype=np.float32) if embs else np.zeros((0, 512), dtype=np.float32)
        np.savez(cache, embs=embs, labels=np.array(labels), sig=np.array(sig))
        return embs, labels

    def identify(self, emb):
        """Return (name, score) or None. Score per person = best of their enrolled photos."""
        if len(self.embs) == 0:
            return None
        sims = self.embs @ emb
        best = {}
        for s, l in zip(sims, self.labels):
            best[l] = max(best.get(l, -1.0), float(s))
        ranked = sorted(best.items(), key=lambda x: -x[1])
        if not ranked or ranked[0][1] < self.thresh:
            return None
        if len(ranked) > 1 and (ranked[0][1] - ranked[1][1]) < self.margin:
            return None
        return ranked[0]

    def vote(self, tid, person_crop):
        """Inspect upper head region of a person crop and return (name, score) when confident."""
        self.stats["tried"] += 1
        if person_crop is None or person_crop.size == 0:
            return None
        h, w = person_crop.shape[:2]
        head = person_crop[: max(1, int(h * 0.55))]
        if head.size == 0:
            return None

        scale = min(4.0, max(1.0, 220.0 / max(w, 1)))
        if scale > 1.0:
            head = cv2.resize(head, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        faces = self.app.get(head)
        if not faces:
            self.stats["no_face"] += 1
            return None

        f = max(faces, key=lambda x: x.det_score)
        face_w_orig = (f.bbox[2] - f.bbox[0]) / scale
        if f.det_score < 0.45 or face_w_orig < 22:
            self.stats["low_quality"] += 1
            return None

        hit = self.identify(f.normed_embedding)
        if hit is None:
            self.stats["no_match"] += 1
            return None

        self.stats["matched"] += 1
        name, score = hit
        self.votes[tid].append((name, score))
        scores_for_name = [s for n, s in self.votes[tid] if n == name]
        if score >= self.strong or len(scores_for_name) >= self.votes_needed:
            return name, round(float(max(scores_for_name)), 2)
        return None

    def reset(self, tid):
        """Clear accumulated votes for a track ID."""
        self.votes.pop(tid, None)