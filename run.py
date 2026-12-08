"""End to end: generate rev A/B, train symbol model, detect + OCR both sheets, report changes."""
from pathlib import Path
import numpy as np
from PIL import Image

import gen, symbols, ocr, diff


def main(out="output"):
    Path(out).mkdir(exist_ok=True)
    a = gen.make_sheet(7); b = gen.revise(a, 3)
    ia = gen.render(a, f"{out}/rev_A.png"); ib = gen.render(b, f"{out}/rev_B.png")
    model, acc = symbols.train()
    da = symbols.detect(np.asarray(ia), model); db = symbols.detect(np.asarray(ib), model)
    truth = len(a.symbols)
    hits = sum(any(abs(d["x"] - s["x"]) < 6 and abs(d["y"] - s["y"]) < 6 and d["cls"] == s["cls"] for d in da) for s in a.symbols)
    sa, pa = ocr.parse(ocr.lines(ocr.read_words(ia))); sb, pb = ocr.parse(ocr.lines(ocr.read_words(ib)))
    sym = diff.match_symbols(da, db); ann = diff.compare_annotations(sa, sb, pa, pb)
    mask = diff.pixel_diff(ia, ib)
    Image.fromarray((~mask * 255).astype("uint8")).save(f"{out}/diff_mask.png")
    lines = ["# Drawing revision report (synthetic)", "",
             f"Symbol classifier hold-out accuracy: {acc:.1%}",
             f"Symbol detection recall on rev A: {hits}/{truth}",
             f"Structures read by OCR: rev A {len(sa)}, rev B {len(sb)}; pipe labels: {len(pa)} / {len(pb)}", "",
             "## Symbol changes",
             *[f"- moved {m[0]['cls']} ({m[0]['x']},{m[0]['y']}) -> ({m[1]['x']},{m[1]['y']}), {m[2]} px" for m in sym["moved"]],
             *[f"- removed {s['cls']} at ({s['x']},{s['y']})" for s in sym["removed"]],
             *[f"- added {s['cls']} at ({s['x']},{s['y']})" for s in sym["added"]], "",
             "## Annotation changes", *([f"- {c}" for c in ann] or ["- none"]), "",
             f"Changed pixels: {int(mask.sum())}"]
    Path(f"{out}/report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
