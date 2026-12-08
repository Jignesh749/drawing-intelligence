"""OCR with Tesseract and parsing of drawing annotations into structured records."""
import re
import pytesseract
from PIL import Image

STRUCT = re.compile(r"\b(MH|V|HYD|CB)-(\d+)\b.*?INV\s*([0-9]{3}\.[0-9]{1,2})")
PIPE = re.compile(r"\b(200|250|300|375|450)\s*mm\s*(PVC|CONC|DI)\b")


def read_words(img: Image.Image, scale: int = 2):
    """Tesseract on a 2x upscaled sheet; coordinates are mapped back to the original scale."""
    big = img.resize((img.width * scale, img.height * scale))
    d = pytesseract.image_to_data(big, config="--psm 11", output_type=pytesseract.Output.DICT)
    return [{"text": t, "x": d["left"][i] // scale, "y": d["top"][i] // scale, "conf": float(d["conf"][i])}
            for i, t in enumerate(d["text"]) if t.strip()]


def lines(words, y_tol=8):
    """Group words into text lines by y position, then left-to-right."""
    rows = []
    for w in sorted(words, key=lambda w: (w["y"], w["x"])):
        for r in rows:
            if abs(r[0]["y"] - w["y"]) <= y_tol and abs(r[-1]["x"] - w["x"]) < 220:
                r.append(w); break
        else:
            rows.append([w])
    return [{"text": " ".join(x["text"] for x in sorted(r, key=lambda w: w["x"])),
             "x": min(x["x"] for x in r), "y": r[0]["y"]} for r in rows]


def parse(text_lines):
    structures, pipes = {}, []
    for l in text_lines:
        t = l["text"].replace("—", "-")
        m = STRUCT.search(t)
        if m:
            structures[f"{m.group(1)}-{m.group(2)}"] = {"invert": float(m.group(3)), "x": l["x"], "y": l["y"]}
        p = PIPE.search(t)
        if p:
            pipes.append({"size_mm": int(p.group(1)), "material": p.group(2), "x": l["x"], "y": l["y"]})
    return structures, pipes
