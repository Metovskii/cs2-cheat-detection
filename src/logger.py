"""Adım adım loglama + episodik bellek.

- logs/run_<zaman>.log : her çalıştırmanın ayrıntılı, zaman damgalı logu
- logs/runs.jsonl      : makine-okunur adım kayıtları (adım, süre, özet metrikler)
- memory/EPISODIC_MEMORY.md : insan-okunur "ne yaptık, ne bulduk, neden" günlüğü
  (rapor yazarken doğrudan kaynak olarak kullanılabilir)
"""
import json
import logging
import time
from contextlib import contextmanager
from datetime import datetime

from . import config

_RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
_logger = None


def get_logger() -> logging.Logger:
    global _logger
    if _logger is not None:
        return _logger
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger("cs2cd")
    lg.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(config.LOG_DIR / f"run_{_RUN_ID}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    lg.addHandler(fh)
    lg.addHandler(sh)
    _logger = lg
    return lg


def remember(title: str, body: str) -> None:
    """Episodik belleğe bir kayıt ekler (Markdown)."""
    config.MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(config.MEMORY_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n### [{stamp}] (run {_RUN_ID}) {title}\n\n{body.strip()}\n")


def record(step: str, payload: dict) -> None:
    config.RUNS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(config.RUNS_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"run": _RUN_ID, "step": step, "time": datetime.now().isoformat(), **payload},
                           ensure_ascii=False, default=str) + "\n")


@contextmanager
def step(name: str):
    lg = get_logger()
    lg.info("=" * 70)
    lg.info(f"ADIM BAŞLADI: {name}")
    t0 = time.time()
    try:
        yield lg
    except Exception:
        lg.exception(f"ADIM HATA: {name}")
        record(name, {"status": "error", "seconds": round(time.time() - t0, 1)})
        raise
    dt = round(time.time() - t0, 1)
    lg.info(f"ADIM BİTTİ: {name} ({dt} sn)")
    record(name, {"status": "ok", "seconds": dt})
