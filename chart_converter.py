import math, json
from collections import defaultdict, Counter

import cv2
import numpy as np

# -----------------------------
# Preprocess
# -----------------------------
def preprocess_image(img_bgr, min_side=1024):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    scale = max(1.0, min_side / max(h, w))
    if scale > 1.01:
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
    img = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
    return img

# -----------------------------
# Geometry helpers
# -----------------------------
def centroid(points):
    arr = np.array(points, dtype=np.float32)
    return tuple(arr.mean(axis=0)) if len(arr) else (0.0, 0.0)

def polar_angle(p, c):
    return math.atan2(p[1]-c[1], p[0]-c[0])

def radius(p, c):
    dx, dy = p[0]-c[0], p[1]-c[1]
    return math.hypot(dx, dy)

# -----------------------------
# Round grouping by radius
# -----------------------------
def group_by_round(dets, center, k=None, eps=40):
    """
    dets: [{'cls':'dc','conf':0.85,'xy':(x,y), 'r':float}, ...]
    center: (cx,cy)
    k: if you want fixed number of rounds; otherwise DBSCAN-like by eps (pixels)
    """
    # compute radius
    for d in dets:
        d['r'] = radius(d['xy'], center)

    if k:
        # k-means on r
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=k, n_init='auto', random_state=0)
        r_vals = np.array([[d['r']] for d in dets])
        labels = km.fit_predict(r_vals)
    else:
        # simple 1D clustering by gap (DBSCAN-like)
        sorted_idx = np.argsort([d['r'] for d in dets])
        labels = np.zeros(len(dets), dtype=int) - 1
        current_label = -1
        last_r = None
        for i in sorted_idx:
            rr = dets[i]['r']
            if (last_r is None) or (abs(rr - last_r) > eps):
                current_label += 1
            labels[i] = current_label
            last_r = rr

    rounds = defaultdict(list)
    for d, lab in zip(dets, labels):
        rounds[int(lab)].append(d)

    # sort round keys inner→outer
    return [rounds[k] for k in sorted(rounds.keys())]

# -----------------------------
# Stitch collapsing within a round
# -----------------------------
def collapse_stitches(sorted_dets):
    """
    Merge consecutive same-class detections into counts (e.g., 'dc x9')
    sorted_dets: list sorted by angle
    """
    if not sorted_dets:
        return []
    out = []
    prev = sorted_dets[0]['cls']
    cnt = 1
    for d in sorted_dets[1:]:
        if d['cls'] == prev:
            cnt += 1
        else:
            out.append((prev, cnt))
            prev, cnt = d['cls'], 1
    out.append((prev, cnt))
    return out

# -----------------------------
# Translator (config-driven)
# -----------------------------
def load_symbol_map(path="symbol_map.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def render_phrase(cls, count, m):
    """m is symbol map dict: {'dc': {'label':'double crochet','abbr':'dc'}}"""
    info = m.get(cls, {"abbr": cls, "label": cls})
    abbr = info.get("abbr", cls)
    if count <= 1:
        return abbr
    return f"{count} {abbr}"

def translate_round(round_idx, round_dets, center, sym_map):
    # sort by angle
    for d in round_dets:
        d['ang'] = polar_angle(d['xy'], center)
    round_dets_sorted = sorted(round_dets, key=lambda d: d['ang'])

    merged = collapse_stitches(round_dets_sorted)
    parts = [render_phrase(cls, n, sym_map) for cls, n in merged]

    # Optional: detect 'corner' tokens and enrich text
    # Example: replace 'corner' + 'ch x2' into 'corner: ch-2'
    return f"Round {round_idx+1}: " + ", ".join(parts) + "."

# -----------------------------
# Main converter
# -----------------------------
def convert_detections_to_text(detections, sym_map, force_rounds=None):
    """
    detections: list of dicts from your model:
      {'class_name': 'dc', 'conf': 0.82, 'bbox': [x,y,w,h], 'xy': (cx,cy)}
    """
    if not detections:
        return "No stitches detected."

    center = centroid([d['xy'] for d in detections])

        # Use a global minimum confidence (still allow overriding via symbol_map if present)
    global_min = 0.15
    per_class_th = {
        k: min(sym_map.get(k, {}).get("threshold", global_min), global_min)
        for k in set(d['class_name'] for d in detections)
    }

    # Filter & NMS per class
    kept = []
    for cls in set([d['class_name'] for d in detections]):
        th = per_class_th.get(cls, global_min)
        cls_d = [d for d in detections if d['class_name'] == cls and d['conf'] >= th]

        # simple NMS by center distance
        cls_d = sorted(cls_d, key=lambda x: -x['conf'])
        used = []
        min_dist = sym_map.get(cls, {}).get("nms_min_dist", 8)
        for d in cls_d:
            if all(math.hypot(d['xy'][0]-u['xy'][0], d['xy'][1]-u['xy'][1]) > min_dist for u in used):
                used.append(d)
        kept.extend(used)

    # standardize keys for downstream
    dets = [{'cls': d['class_name'], 'conf': d['conf'], 'xy': d['xy']} for d in kept]

    # Group into rounds
    rounds = group_by_round(dets, center, k=force_rounds)

    # Translate each round
    lines = []
    for i, rr in enumerate(rounds):
        line = translate_round(i, rr, center, sym_map)
        lines.append(line)

    return "\n".join(lines)
