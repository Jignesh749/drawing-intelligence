"""Generate synthetic civil 'plan view' drawings (sewer/watermain style) and a second revision.
Everything is simulated: random pipe runs, symbols (manhole, valve, hydrant, catch basin) and labels."""
import random
from dataclasses import dataclass, field, asdict
from PIL import Image, ImageDraw, ImageFont

W, H = 1400, 900
CLASSES = ["manhole", "valve", "hydrant", "catchbasin"]


def _font(size):
    for p in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_symbol(d: ImageDraw.ImageDraw, cls: str, x: int, y: int, r: int = 14):
    if cls == "manhole":
        d.ellipse([x - r, y - r, x + r, y + r], outline=0, width=3)
        d.line([x - r + 4, y, x + r - 4, y], fill=0, width=2)
    elif cls == "valve":
        d.polygon([(x - r, y - r), (x + r, y + r), (x + r, y - r), (x - r, y + r)], outline=0, width=3)
    elif cls == "hydrant":
        d.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], outline=0, width=3)
        d.ellipse([x - 3, y, x + 3, y + 6], fill=0)
    elif cls == "catchbasin":
        d.rectangle([x - r, y - r, x + r, y + r], outline=0, width=3)
        d.line([x - r, y - r, x + r, y + r], fill=0, width=2)


@dataclass
class Sheet:
    symbols: list = field(default_factory=list)   # dicts: id, cls, x, y
    labels: list = field(default_factory=list)    # dicts: text, x, y
    pipes: list = field(default_factory=list)     # (x1, y1, x2, y2)


def make_sheet(seed: int = 0, n_symbols: int = 14) -> Sheet:
    rng = random.Random(seed)
    s = Sheet()
    pts = []
    while len(pts) < n_symbols:
        x, y = rng.randint(120, W - 220), rng.randint(120, H - 120)
        if all(abs(x - a) + abs(y - b) > 140 for a, b in pts):
            pts.append((x, y))
    for i, (x, y) in enumerate(pts):
        cls = rng.choice(CLASSES)
        prefix = {"manhole": "MH", "valve": "V", "hydrant": "HYD", "catchbasin": "CB"}[cls]
        sid = f"{prefix}-{i + 1}"
        s.symbols.append({"id": sid, "cls": cls, "x": x, "y": y})
        inv = round(rng.uniform(145, 160), 2)
        s.labels.append({"text": f"{sid} INV {inv}", "x": x + 22, "y": y - 30})
    for (a, b) in zip(pts, pts[1:]):
        s.pipes.append((*a, *b))
        mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        size = rng.choice([200, 250, 300, 375, 450])
        mat = rng.choice(["PVC", "CONC", "DI"])
        s.labels.append({"text": f"{size}mm {mat}", "x": mid[0] + 8, "y": mid[1] + 6})
    return s


def revise(sheet: Sheet, seed: int = 1) -> Sheet:
    """Revision B: move one symbol, delete one, add one, change one pipe label."""
    rng = random.Random(seed)
    import copy
    b = copy.deepcopy(sheet)
    mv = rng.randrange(len(b.symbols)); b.symbols[mv]["x"] += 60
    rm = (mv + 3) % len(b.symbols); removed = b.symbols.pop(rm)
    b.labels = [l for l in b.labels if not l["text"].startswith(removed["id"] + " ")]
    b.symbols.append({"id": "HYD-99", "cls": "hydrant", "x": W - 150, "y": 130})
    b.labels.append({"text": "HYD-99 INV 151.20", "x": W - 128, "y": 100})
    pipe_lbls = [l for l in b.labels if "mm" in l["text"]]
    pipe_lbls[0]["text"] = pipe_lbls[0]["text"].replace("PVC", "DI").replace("CONC", "PVC") if "DI" not in pipe_lbls[0]["text"] else pipe_lbls[0]["text"].replace("DI", "PVC")
    return b


def render(sheet: Sheet, path: str):
    img = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(img)
    for x1, y1, x2, y2 in sheet.pipes:
        d.line([x1, y1, x2, y1], fill=90, width=2)
        d.line([x2, y1, x2, y2], fill=90, width=2)
    f = _font(15)
    for s in sheet.symbols:
        d.rectangle([s["x"] - 18, s["y"] - 18, s["x"] + 18, s["y"] + 18], fill=255)
        draw_symbol(d, s["cls"], s["x"], s["y"])
    for l in sheet.labels:
        box = d.textbbox((l["x"], l["y"]), l["text"], font=f)
        d.rectangle([box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2], fill=255)  # CAD-style text mask
        d.text((l["x"], l["y"]), l["text"], fill=0, font=f)
    d.rectangle([W - 330, H - 80, W - 10, H - 10], outline=0, width=2)
    d.text((W - 320, H - 70), "SYNTHETIC PLAN - NOT FOR CONSTRUCTION", fill=0, font=_font(12))
    img.save(path)
    return img
