import numpy as np
import pytest

import gen, symbols, ocr, diff


def test_parse_annotations():
    lines = [{"text": "MH-12 INV 152.30", "x": 10, "y": 10}, {"text": "300mm PVC", "x": 50, "y": 60},
             {"text": "random note", "x": 0, "y": 0}]
    s, p = ocr.parse(lines)
    assert s["MH-12"]["invert"] == 152.30
    assert p[0] == {"size_mm": 300, "material": "PVC", "x": 50, "y": 60}


def test_match_symbols_finds_move_add_remove():
    a = [{"cls": "manhole", "x": 100, "y": 100}, {"cls": "valve", "x": 300, "y": 300}]
    b = [{"cls": "manhole", "x": 160, "y": 100}, {"cls": "hydrant", "x": 500, "y": 500}]
    r = diff.match_symbols(a, b)
    assert len(r["moved"]) == 1 and len(r["removed"]) == 1 and len(r["added"]) == 1


def test_compare_annotations_reports_material_change():
    ch = diff.compare_annotations({}, {}, [{"size_mm": 300, "material": "PVC", "x": 10, "y": 10}],
                                  [{"size_mm": 300, "material": "DI", "x": 12, "y": 11}])
    assert ch and "PVC" in ch[0] and "DI" in ch[0]


@pytest.mark.slow
def test_detection_recall_on_synthetic_sheet():
    sheet = gen.make_sheet(7)
    img = gen.render(sheet, "/tmp/_t.png")
    model, acc = symbols.train(n_per_class=300, epochs=6)
    assert acc > 0.95
    dets = symbols.detect(np.asarray(img), model)
    hits = sum(any(abs(d["x"] - s["x"]) < 6 and abs(d["y"] - s["y"]) < 6 and d["cls"] == s["cls"] for d in dets)
               for s in sheet.symbols)
    assert hits / len(sheet.symbols) >= 0.8
