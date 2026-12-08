"""Compare two drawing revisions: symbol changes (added / removed / moved) and annotation changes."""
import numpy as np


def match_symbols(a, b, max_dist=90):
    used, moved, same = set(), [], []
    for i, s in enumerate(a):
        best, bd = None, 1e9
        for j, t in enumerate(b):
            if j in used or t["cls"] != s["cls"]:
                continue
            d = np.hypot(s["x"] - t["x"], s["y"] - t["y"])
            if d < bd:
                best, bd = j, d
        if best is not None and bd <= max_dist:
            used.add(best)
            (same if bd <= 6 else moved).append((s, b[best], round(float(bd), 1)))
    removed = [s for i, s in enumerate(a) if not any(s is m[0] for m in same + moved)]
    added = [t for j, t in enumerate(b) if j not in used]
    return {"unchanged": same, "moved": moved, "removed": removed, "added": added}


def compare_annotations(struct_a, struct_b, pipes_a, pipes_b, tol=12):
    changes = []
    for k in sorted(set(struct_a) | set(struct_b)):
        if k not in struct_b:
            changes.append(f"structure {k} removed")
        elif k not in struct_a:
            changes.append(f"structure {k} added (INV {struct_b[k]['invert']})")
        elif abs(struct_a[k]["invert"] - struct_b[k]["invert"]) > 0.005:
            changes.append(f"{k} invert {struct_a[k]['invert']} -> {struct_b[k]['invert']}")
    for p in pipes_a:
        near = [q for q in pipes_b if abs(q["x"] - p["x"]) <= tol and abs(q["y"] - p["y"]) <= tol]
        if near and (near[0]["material"], near[0]["size_mm"]) != (p["material"], p["size_mm"]):
            changes.append(f"pipe at ({p['x']},{p['y']}): {p['size_mm']}mm {p['material']} -> "
                           f"{near[0]['size_mm']}mm {near[0]['material']}")
    return changes


def pixel_diff(img_a, img_b, thresh=40):
    a = np.asarray(img_a, dtype=np.int16); b = np.asarray(img_b, dtype=np.int16)
    return (np.abs(a - b) > thresh)
