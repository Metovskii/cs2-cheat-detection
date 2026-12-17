"""Tüm proje ayarları tek yerde. Değiştirmek istediğin her şey burada."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
METRICS_DIR = ROOT / "outputs" / "metrics"
LOG_DIR = ROOT / "logs"
MEMORY_FILE = ROOT / "memory" / "EPISODIC_MEMORY.md"
RUNS_JSONL = ROOT / "logs" / "runs.jsonl"

# --- Veri kaynağı ---------------------------------------------------------
HF_REPO = "CS2CD/CS2CD.Counter-Strike_2_Cheat_Detection"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main"
HF_API_TREE = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main"

# Pilot örneklem: tüm veri ~25 GB; biz küçük, tekrarlanabilir bir alt küme alıyoruz.
SEED = 42
N_CHEATER_MATCHES = 100    # with_cheater_present klasöründen
N_CLEAN_MATCHES = 100      # no_cheater_present klasöründen
MAX_PARQUET_MB = 45        # indirme yükünü sınırlamak için dosya boyutu tavanı

# --- Etiket stratejisi ----------------------------------------------------
# Veri kartı: hileci içeren maçlarda "temiz" etiketinin kesinliği sadece %55.6.
# "clean_matches": negatifler yalnızca hilecisiz maçlardan (daha temiz etiket)
# "all": hileci maçlarındaki işaretlenmemiş oyuncular da negatif sayılır (gürültülü)
NEGATIVE_STRATEGY = "clean_matches"

# Bir oyuncu-maç örneğinin geçerli sayılması için minimum canlı tick sayısı
MIN_ALIVE_TICKS = 2000
# Round başına istatistikler çok kısa demolarda anlamsız: en az bu kadar round'u olan maçlar
MIN_ROUNDS = 3
# Veri kalitesi: lobi genelinde kill başına atış < 3 ise weapon_fire olayları eksik loglanmış demektir
# (gerçek CS'de tipik değer 6+; isabet oranı yapay şişer). Bu maçlar dev ve testten eşit şekilde çıkarılır.
MIN_LOBBY_SHOTS_PER_KILL = 3.0

# Ek sağlamlaştırma (src/strengthen.py)
RESPLIT_SEEDS = [1, 2, 3, 4, 5]   # T9: alternatif dev/test bölmeleri
TARGET_FPR = 0.10                 # T10: triyaj çalışma noktası (dev'de temiz-maç oyuncusu yanlış alarm oranı)

# Dış doğrulama (src/external.py): örneklemde OLMAYAN yeni maçlar, daha geniş boyut sınırıyla
EXTERNAL_SEED = 2026
EXTERNAL_N_PER_FOLDER = 35
EXTERNAL_MAX_MB = 120
EXTERNAL_WORKERS = 3

# --- Değerlendirme --------------------------------------------------------
N_FOLDS = 5                # StratifiedGroupKFold, grup = maç (sızıntıyı önler)
N_REPEATS = 3              # k seçiminde CV farklı seed'lerle tekrarlanır (gürültüyü azaltır)
FEATURE_K_GRID = [3, 5, 8, 10, 12, 15, 20, 25, 30]  # en fazla aday sayısı kadar denenir

# Paralel feature çıkarımı için işlemci sayısı
N_WORKERS = 4

# --- Faz 2 ----------------------------------------------------------------
TEST_FRACTION = 0.20       # maç düzeyinde dokunulmamış test seti
CV_REPEATS_COMPARE = 5     # model karşılaştırması için 5x5 tekrarlı gruplu CV
AGGREGATORS = ["mean", "median", "p75", "top3_mean", "max"]  # round skorlarını oyuncuya birleştirme
BOOTSTRAP_N = 1000         # test setinde maç düzeyinde bootstrap güven aralığı
# Feature seti: "raw" (ham), "relative" (aynı round'daki oyunculara göre fark), "both"
# Ham feature'lar maç bağlamını taşıdığı için (bkz. episodik bellek, kısayol öğrenme) varsayılan "relative".
FEATURE_MODE = "relative"


def design() -> dict:
    """Etiket stratejisi + feature seti: 'design' adımı dev verisiyle seçip
    data/processed/design.json'a yazar; yoksa yukarıdaki varsayılanlar."""
    import json
    p = PROCESSED_DIR / "design.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"strategy": NEGATIVE_STRATEGY, "feature_mode": FEATURE_MODE}
