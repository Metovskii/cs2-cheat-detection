"""ADIM 1 — HuggingFace'ten tekrarlanabilir küçük bir örneklem indir."""
import json
import random
import shutil
import time
import urllib.request

from . import config
from .logger import remember, record


def _list_folder(folder: str) -> dict:
    with urllib.request.urlopen(f"{config.HF_API_TREE}/{folder}", timeout=60) as r:
        items = json.load(r)
    return {it["path"]: it["size"] for it in items}


def _fetch(rel: str, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last = None
    for attempt in range(4):  # zaman aşımı + yeniden deneme (takılan bağlantılara karşı)
        try:
            with urllib.request.urlopen(f"{config.HF_BASE}/{rel}", timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.replace(dest)
            return True
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"İndirilemedi: {rel} ({last})")


def run(lg):
    rng = random.Random(config.SEED)
    plan = {"with_cheater_present": config.N_CHEATER_MATCHES,
            "no_cheater_present": config.N_CLEAN_MATCHES}
    chosen = {}
    for folder, n in plan.items():
        sizes = _list_folder(folder)
        ids = sorted({p.split("/")[-1].split(".")[0] for p in sizes})
        total = len(ids)
        ok = [i for i in ids if sizes.get(f"{folder}/{i}.parquet", 1e12) <= config.MAX_PARQUET_MB * 2**20]
        rng.shuffle(ok)
        pick = sorted(ok[:n], key=int)
        chosen[folder] = pick
        lg.info(f"{folder}: toplam {total} maç, boyut filtresi sonrası {len(ok)}, seçilen {len(pick)} -> {pick}")
        mb = 0
        for i in pick:
            for ext in ("parquet", "json"):
                rel = f"{folder}/{i}.{ext}"
                new = _fetch(rel, config.RAW_DIR / folder / f"{i}.{ext}")
                mb += sizes.get(rel, 0) / 2**20
                lg.info(f"  {'indirildi' if new else 'zaten var'}: {rel}")
        lg.info(f"{folder}: ~{mb:.0f} MB")
    (config.RAW_DIR / "sample_manifest.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    (config.PROCESSED_DIR / "sample_manifest.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    record("download", {"chosen": chosen})
    remember("Adım 1 — Örneklem indirildi",
             f"Seed={config.SEED}; {len(chosen['with_cheater_present'])} hileci-içeren maç + "
             f"{len(chosen['no_cheater_present'])} hilecisiz maç (parquet <= {config.MAX_PARQUET_MB} MB). "
             f"Liste: data/raw/sample_manifest.json. Tam veri 795 maç; bu bir pilot çalışma.")
