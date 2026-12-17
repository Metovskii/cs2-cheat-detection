"""Orkestratör: tüm boru hattını sırayla (veya seçilen adımları) çalıştırır.

Kullanım:
    python run_pipeline.py                                  # tüm adımlar
    python run_pipeline.py --steps preprocess analysis      # seçilen adımlar
    python run_pipeline.py --from compare                   # bir adımdan sonuna kadar
"""
import argparse
import importlib

from src.logger import get_logger, step

STEPS = {
    "download": "src.download",            # 1  HuggingFace örneklemi
    "split": "src.split",                  # 2  dokunulmamış test seti (maç düzeyi)
    "round_features": "src.round_features",  # 3  oyuncu-round feature çıkarımı
    "design": "src.design",                # 4  kısayol teşhisi + strateji × feature seti seçimi (dev)
    "preprocess": "src.preprocess",        # 5  temizlik, normalizasyon
    "analysis": "src.feature_analysis",    # 6  feature analizi + k seçimi
    "compare": "src.compare",              # 7  tuning + 5x5 CV + istatistiksel test
    "final_test": "src.final_test",        # 8  test seti, kurallar, hata analizi, demo verisi
    "robustness": "src.robustness",        # 9  sağlamlık: tuzaklar, K/D'ye karşı bootstrap, feature envanteri, örneklem
    "strengthen": "src.strengthen",        # 10 ek sağlamlaştırma: kurallar CV'de, tekrarlı bölme, çalışma noktası, IF'nin k'sı
    "external": "src.external",            # 11 dış doğrulama: yeni maçlarda donmuş model (uzun maçlar dahil)
    "report": "src.report",                # 12 rapor
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", choices=list(STEPS))
    ap.add_argument("--from", dest="start", choices=list(STEPS))
    a = ap.parse_args()
    names = list(STEPS)
    todo = a.steps or (names[names.index(a.start):] if a.start else names)
    lg = get_logger()
    lg.info(f"Orkestratör başladı. Adımlar: {todo}")
    for name in names:
        if name in todo:
            with step(name) as lg:
                importlib.import_module(STEPS[name]).run(lg)
    lg.info("Orkestratör tamamlandı.")


if __name__ == "__main__":
    main()
