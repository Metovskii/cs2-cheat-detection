"""ADIM 2 — Dokunulmamış test seti: maçların %20'si en başta ayrılır.

Ayrım MAÇ düzeyindedir ve klasöre (hileci-içeren / hilecisiz) göre tabakalıdır.
Feature seçimi, tuning, eşik seçimi gibi TÜM kararlar yalnızca 'dev' maçlarıyla verilir;
test seti final değerlendirmede bir kez kullanılır.
"""
import json
import random

from . import config
from .logger import record, remember


def run(lg):
    manifest = json.loads((config.RAW_DIR / "sample_manifest.json").read_text(encoding="utf-8"))
    rng = random.Random(config.SEED)
    split = {"dev": [], "test": []}
    for folder, ids in manifest.items():
        mids = [f"{folder[:2]}_{i}" for i in ids]
        rng.shuffle(mids)
        n_test = round(len(mids) * config.TEST_FRACTION)
        split["test"] += sorted(mids[:n_test])
        split["dev"] += sorted(mids[n_test:])
        lg.info(f"{folder}: {len(mids) - n_test} dev, {n_test} test maçı")
    (config.PROCESSED_DIR / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    record("split", {k: len(v) for k, v in split.items()})
    remember("Faz 2 / Adım 2 — Dokunulmamış test ayrımı",
             f"Maç düzeyinde, klasöre göre tabakalı %{int(config.TEST_FRACTION * 100)} test: "
             f"{len(split['dev'])} dev / {len(split['test'])} test maçı (data/processed/split.json). "
             f"Test maçları final değerlendirmeye kadar hiçbir kararda kullanılmadı.")
