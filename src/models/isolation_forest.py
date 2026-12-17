"""Isolation Forest — denetimsiz anomali tespiti.

Sadece eğitim fold'undaki TEMİZ (label=0) oyunculara fit edilir; hileciler
"anomali" olarak yüksek skor almalı. Etiket kullanılmadan eğitildiği için
diğer 3 modelle doğrudan aynı şey değildir: rapor ederken bunu vurgula.
"""
from sklearn.ensemble import IsolationForest

NAME = "IsolationForest"
SUPERVISED = False
DEFAULT = dict(n_estimators=300, max_samples="auto", contamination="auto", random_state=42, n_jobs=-1)
PARAM_GRID = {}


def build(**kw):
    return IsolationForest(**{**DEFAULT, **kw})
