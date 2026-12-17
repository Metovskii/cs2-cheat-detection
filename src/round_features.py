"""ADIM 3 — Oyuncu-ROUND bazında feature çıkarımı.

Örnek birimi: (maç, round, oyuncu). Etiket oyuncu bazlıdır (maç JSON'undaki `cheaters`),
bu yüzden bir hilecinin tüm round'ları pozitif sayılır. Round skorları daha sonra
oyuncu-maç düzeyinde birleştirilir (bkz. src/evaluation.py).

Round = aksiyon fazı: `round_freeze_end` tick'i → `total_rounds_played`'in arttığı tick.
Yalnızca oyuncunun canlı, freeze/warmup dışı tick'leri kullanılır.

Feature aileleri:
  A) Nişan kinematiği       — açısal hız/ivme, ani dönüş, hareket
  B) Nişangah–düşman açısı  — YENİ: görünen/görünmeyen düşmana açısal uzaklık,
                              görünmeyeni takip, prefire hatası, hedefe varma süresi
  C) Çatışma sayıları       — kill, hasar, atış, isabet, görmeden kill/isabet
  D) Çatışma oranları       — isabet oranı, kafa isabeti, reaksiyon süresi
"""
import json

import numpy as np
import pandas as pd

from . import config
from .logger import record, remember

TICKRATE = 64
EYE_H = 64.0           # göz/kafa yüksekliği (doğrulandı: kill anında medyan hata 0.93°)
HIDDEN_RANGE = 1500.0  # görünmeyen düşman için mesafe sınırı (~38 m)
TRACK_DEG = 10.0       # "takip" eşiği
TARGET_DEG = 3.0       # "hedefte" eşiği
ONSET_GAP = 32         # yeni görüş başlangıcı için önceki görünmezlik süresi (0.5 sn)

TICK_COLS = ["tick", "steamid", "X", "Y", "Z", "yaw", "pitch", "is_alive", "team_num",
             "is_freeze_period", "is_warmup_period", "total_rounds_played", "velocity",
             "is_airborne", "usercmd_mouse_dx", "usercmd_mouse_dy", "approximate_spotted_by"]
NON_GUN = ("knife", "bayonet", "grenade", "flashbang", "molotov", "decoy", "c4", "taser", "smoke", "inc")
NON_GUN_HURT = {"inferno", "hegrenade", "", "world", "knife", "knife_t", "flashbang", "smokegrenade",
                "decoy", "molotov", "incgrenade", "taser"}

FEATURE_DESCRIPTIONS = {
    # A) kinematik
    "aim_speed_mean": "Ortalama açısal hız (°/tick)",
    "aim_speed_p95": "Açısal hız 95. yüzdelik",
    "aim_speed_p99": "Açısal hız 99. yüzdelik",
    "aim_accel_p95": "Açısal ivme 95. yüzdelik",
    "snap_rate": "Hareketli tick'lerde >10°/tick ani dönüş oranı",
    "aim_still_ratio": "Nişanın hiç oynamadığı tick oranı",
    "velocity_mean": "Ortalama hareket hızı",
    "airborne_ratio": "Havada geçen tick oranı",
    "mouse_active_ratio": "Mouse girdisi ≠ 0 tick oranı",
    "aim_no_mouse_ratio": "Nişan döndüğü halde mouse girdisi 0 olan tick oranı",
    "survival_ratio": "Round'un canlı geçirilen oranı",
    # B) nişangah–düşman
    "xhair_vis_err_median": "Görünen en yakın düşmana nişangah açısı (medyan °)",
    "xhair_hidden_err_median": "Görünmeyen (duvar arkası) düşmana nişangah açısı (medyan °)",
    "hidden_track_ratio": f"Görünmeyen düşman varken nişangahın ona <{TRACK_DEG:.0f}° olduğu tick oranı",
    "prefire_err_median": "Düşman görünür olduğu anda nişangah açısı (medyan °)",
    "time_to_target_median": f"Düşman göründükten sonra nişangahın <{TARGET_DEG:.0f}° gelmesi (sn)",
    "prehit_err_median": "İlk isabetten 8 tick önce kurbana nişangah açısı (°)",
    # C) sayılar
    "kills": "Kill sayısı", "hs_kills": "Headshot kill", "unspotted_kills": "Kurbanı görmeden kill",
    "wallbang_kills": "Duvar delerek kill", "died": "Round'da öldü mü (0/1)", "damage": "Verilen hasar",
    "shots": "Silah atışı", "gun_hits": "Silah isabeti", "head_hits": "Kafa isabeti",
    "first_hits": "Çatışma başlatan isabet sayısı", "unseen_first_hits": "Görmeden çatışma başlatan isabet",
    # D) oranlar
    "accuracy": "İsabet / atış", "head_hit_ratio": "Kafa isabeti / isabet",
    "reaction_time_median": "Görmeye başlamadan isabete süre (sn, medyan)",
    "kill_distance_mean": "Ortalama kill mesafesi", "prekill_flick_mean": "Kill öncesi 0.25 sn maks açısal hız",
}


def _pivot(df, T, P):
    ti = np.searchsorted(T, df["tick"].to_numpy())
    pj = df["steamid"].map({p: i for i, p in enumerate(P)}).to_numpy()

    def arr(col, dtype=np.float32, fill=np.nan):
        a = np.full((len(T), len(P)), fill, dtype=dtype)
        a[ti, pj] = df[col].to_numpy().astype(dtype)
        return a
    A = {c: arr(c) for c in ["X", "Y", "Z", "yaw", "pitch", "team_num", "velocity",
                              "usercmd_mouse_dx", "usercmd_mouse_dy", "total_rounds_played"]}
    for c in ["is_alive", "is_freeze_period", "is_warmup_period", "is_airborne"]:
        A[c] = arr(c, bool, False) if df[c].dtype == bool else arr(c, np.float32, 0) > 0.5
    # S[t, i, j] = i, j'yi görüyor (j'nin spotted_by listesinde i var)
    S = np.zeros((len(T), len(P), len(P)), dtype=bool)
    pidx = {p: i for i, p in enumerate(P)}
    has = df["approximate_spotted_by"].map(len).to_numpy() > 0
    for t, j, lst in zip(ti[has], pj[has], df["approximate_spotted_by"].to_numpy()[has]):
        for s in lst:
            i = pidx.get(s)
            if i is not None:
                S[t, i, j] = True
    return A, S


def _angles(A, chunk=8000):
    """E[t,i,j]: i'nin bakış yönü ile j'nin kafası arasındaki açı (°); D: mesafe."""
    T, P = A["X"].shape
    E = np.full((T, P, P), np.nan, np.float32)
    D = np.full((T, P, P), np.nan, np.float32)
    for s in range(0, T, chunk):
        sl = slice(s, s + chunk)
        pos = np.stack([A["X"][sl], A["Y"][sl], A["Z"][sl] + EYE_H], -1)
        v = pos[:, None, :, :] - pos[:, :, None, :]
        yr, pr = np.radians(A["yaw"][sl]), np.radians(A["pitch"][sl])
        dv = np.stack([np.cos(pr) * np.cos(yr), np.cos(pr) * np.sin(yr), -np.sin(pr)], -1)
        n = np.linalg.norm(v, axis=-1)
        cos = (v * dv[:, :, None, :]).sum(-1) / (n + 1e-6)
        E[sl] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        D[sl] = n
    return E, D


def _rounds(meta, T, A):
    starts = sorted({e["tick"] for e in meta.get("round_freeze_end", [])})
    trp = np.nanmax(A["total_rounds_played"], axis=1)
    change = T[1:][np.diff(trp) > 0]
    out = []
    for k, f in enumerate(starts):
        nxt = [c for c in change if c > f]
        end = nxt[0] if nxt else T[-1] + 1
        if k + 1 < len(starts):
            end = min(end, starts[k + 1])
        out.append((k + 1, f, end))
    return out


def _med(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(np.median(x)) if len(x) else np.nan


def extract_match(parquet_path, json_path, folder, match_id) -> list[dict]:
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    cheaters = {c["steamid"] for c in meta.get("cheaters", [])}
    info = (meta.get("CSstats_info") or [{}])[0]
    df = pd.read_parquet(parquet_path, columns=TICK_COLS)
    df = df[df["steamid"].notna()]
    T = np.sort(df["tick"].unique())
    P = sorted(df["steamid"].unique())
    pidx = {p: i for i, p in enumerate(P)}
    A, S = _pivot(df, T, P)
    del df
    E, D = _angles(A)
    nP = len(P)

    alive = A["is_alive"] & ~A["is_freeze_period"] & ~A["is_warmup_period"]
    contiguous = np.concatenate([[False], np.diff(T) == 1])
    dyaw = np.abs((np.diff(A["yaw"], axis=0, prepend=np.nan) + 180) % 360 - 180)
    dpit = np.abs(np.diff(A["pitch"], axis=0, prepend=np.nan))
    sp = np.sqrt(dyaw ** 2 + dpit ** 2)
    sp_ok = alive & np.roll(alive, 1, axis=0) & contiguous[:, None]
    sp = np.where(sp_ok, sp, np.nan)
    acc = np.abs(np.diff(sp, axis=0, prepend=np.nan))

    team = A["team_num"]
    enemy = (team[:, :, None] != team[:, None, :]) & A["is_alive"][:, None, :] & alive[:, :, None]
    enemy &= ~np.eye(nP, dtype=bool)[None]
    vis = enemy & S
    hid = enemy & ~S & (D < HIDDEN_RANGE)
    vis_err = np.where(vis, E, np.inf).min(-1)
    hid_err = np.where(hid, E, np.inf).min(-1)
    vis_err[np.isinf(vis_err)] = np.nan
    hid_err[np.isinf(hid_err)] = np.nan

    # görüş başlangıçları (onset): S yanlıştan doğruya, öncesinde 0.5 sn görünmezlik
    onset_err = {i: [] for i in range(nP)}
    onset_ttt = {i: [] for i in range(nP)}
    cs = np.cumsum(vis, axis=0)
    ts, is_, js = np.nonzero(vis[1:] & ~vis[:-1])
    for t, i, j in zip(ts + 1, is_, js):
        lo = max(t - ONSET_GAP, 0)
        if cs[t - 1, i, j] - (cs[lo - 1, i, j] if lo > 0 else 0) > 0:
            continue
        onset_err[i].append((t, E[t, i, j]))
        w = E[t:t + TICKRATE, i, j]
        hit = np.nonzero(w < TARGET_DEG)[0]
        onset_ttt[i].append((t, hit[0] / TICKRATE if len(hit) else np.nan))

    def tix(tick):
        return min(np.searchsorted(T, tick), len(T) - 1)

    def seen(i, j, t, back=8):
        return bool(S[max(t - back, 0):t + 1, i, j].any())

    def reaction(i, j, t, max_back=TICKRATE * 3):
        if not S[max(t - 8, 0):t + 1, i, j].any():
            return None
        k = t
        while k > 0 and t - k < max_back and S[max(k - 2, 0):k, i, j].any():
            k -= 1
        return (t - k) / TICKRATE

    deaths = pd.DataFrame(meta.get("player_death", []))
    hurt = pd.DataFrame(meta.get("player_hurt", []))
    fire = pd.DataFrame(meta.get("weapon_fire", []))
    rounds = _rounds(meta, T, A)
    rows = []
    for rnum, start, end in rounds:
        t0, t1 = np.searchsorted(T, start), np.searchsorted(T, end)
        if t1 - t0 < TICKRATE * 5:
            continue
        def ev(dfe):
            return dfe[(dfe["tick"] >= start) & (dfe["tick"] < end)] if len(dfe) else dfe
        rd, rh, rf = ev(deaths), ev(hurt), ev(fire)
        for sid in P:
            i = pidx[sid]
            m = alive[t0:t1, i]
            if m.sum() < TICKRATE * 3:
                continue
            s = sp[t0:t1, i][m]
            s = s[~np.isnan(s)]
            a = acc[t0:t1, i][m]
            a = a[~np.isnan(a)]
            moving = s[s > 0.01]
            mdx, mdy = A["usercmd_mouse_dx"][t0:t1, i][m], A["usercmd_mouse_dy"][t0:t1, i][m]
            no_mouse = (np.nan_to_num(mdx) == 0) & (np.nan_to_num(mdy) == 0)
            sp_m = sp[t0:t1, i][m]
            r = {"match_id": f"{folder[:2]}_{match_id}", "folder": folder, "steamid": sid, "round": rnum,
                 "map": info.get("map"), "avg_rank": info.get("avg_rank"),
                 "label": int(sid in cheaters), "match_has_cheater": int(folder == "with_cheater_present"),
                 "alive_seconds": m.sum() / TICKRATE,
                 "aim_speed_mean": s.mean() if len(s) else np.nan,
                 "aim_speed_p95": np.percentile(s, 95) if len(s) else np.nan,
                 "aim_speed_p99": np.percentile(s, 99) if len(s) else np.nan,
                 "aim_accel_p95": np.percentile(a, 95) if len(a) else np.nan,
                 "snap_rate": (moving > 10).mean() if len(moving) else np.nan,
                 "aim_still_ratio": (s <= 0.01).mean() if len(s) else np.nan,
                 "velocity_mean": float(np.nanmean(A["velocity"][t0:t1, i][m])),
                 "airborne_ratio": A["is_airborne"][t0:t1, i][m].mean(),
                 "mouse_active_ratio": (~no_mouse).mean(),
                 "aim_no_mouse_ratio": ((sp_m > 1) & no_mouse).sum() / max((sp_m > 1).sum(), 1),
                 "survival_ratio": m.sum() / (t1 - t0)}
            ve, he = vis_err[t0:t1, i][m], hid_err[t0:t1, i][m]
            r["xhair_vis_err_median"] = _med(ve)
            r["xhair_hidden_err_median"] = _med(he)
            hv = he[~np.isnan(he)]
            r["hidden_track_ratio"] = (hv < TRACK_DEG).mean() if len(hv) >= TICKRATE else np.nan
            r["prefire_err_median"] = _med([e for t, e in onset_err[i] if t0 <= t < t1])
            r["time_to_target_median"] = _med([x for t, x in onset_ttt[i] if t0 <= t < t1])

            k = rd[(rd["attacker_steamid"] == sid) & (rd["user_steamid"] != sid)] if len(rd) else rd
            k = k[k["user_steamid"].isin(pidx)] if len(k) else k
            r["kills"] = len(k)
            r["died"] = int(len(rd) > 0 and (rd["user_steamid"] == sid).any())
            if len(k):
                kt = [tix(t) for t in k["tick"]]
                kj = [pidx[v] for v in k["user_steamid"]]
                r["hs_kills"] = int(k["headshot"].fillna(False).astype(bool).sum())
                r["unspotted_kills"] = int(sum(not seen(i, j, t) for j, t in zip(kj, kt)))
                r["wallbang_kills"] = int((k["penetrated"].fillna(0) > 0).sum())
                r["kill_distance_mean"] = float(k["distance"].astype(float).mean())
                r["prekill_flick_mean"] = float(np.nanmean([np.nanmax(sp[max(t - 16, 0):t + 1, i]) for t in kt]))
            else:
                r.update(hs_kills=0, unspotted_kills=0, wallbang_kills=0, kill_distance_mean=np.nan,
                         prekill_flick_mean=np.nan)

            h = rh[(rh["attacker_steamid"] == sid) & (rh["user_steamid"] != sid)] if len(rh) else rh
            r["damage"] = float(h["dmg_health"].astype(float).sum()) if len(h) else 0.0
            gh = h[~h["weapon"].fillna("").isin(NON_GUN_HURT) & h["user_steamid"].isin(pidx)] if len(h) else h
            f = rf[rf["user_steamid"] == sid] if len(rf) else rf
            r["shots"] = int((~f["weapon"].fillna("").str.contains("|".join(NON_GUN))).sum()) if len(f) else 0
            r["gun_hits"] = len(gh)
            r["head_hits"] = int((gh["hitgroup"] == "head").sum()) if len(gh) else 0
            r["accuracy"] = min(r["gun_hits"] / r["shots"], 1.0) if r["shots"] else np.nan
            r["head_hit_ratio"] = r["head_hits"] / r["gun_hits"] if r["gun_hits"] else np.nan
            reacts, unseen, prehit, last = [], 0, [], {}
            for v, t in (zip(gh["user_steamid"], gh["tick"]) if len(gh) else []):
                j, tt = pidx[v], tix(t)
                if t - last.get(v, -10 ** 9) > TICKRATE * 2:
                    rt = reaction(i, j, tt)
                    if rt is None:
                        unseen += 1
                    else:
                        reacts.append(rt)
                    prehit.append(E[max(tt - 8, 0), i, j])
                last[v] = t
            r["first_hits"] = len(reacts) + unseen
            r["unseen_first_hits"] = unseen
            r["reaction_time_median"] = _med(reacts)
            r["prehit_err_median"] = _med(prehit)
            rows.append(r)
    return rows


def add_relative(df: pd.DataFrame) -> pd.DataFrame:
    """Her feature için aynı maç+round'daki TÜM oyuncuların medyanına göre fark (rel_*).

    Neden: Ham feature'lar maç bağlamını taşır (hileci olan maçta dürüst oyuncular da
    daha az hasar verir, daha çabuk ölür). Göreli feature'lar "bu round'da diğer
    oyunculara göre ne kadar sıra dışı?" sorusunu sorar ve bağlamı sönümler.
    Medyan, etiket stratejisinden ÖNCE, maçtaki herkesle hesaplanır.
    """
    feats = list(FEATURE_DESCRIPTIONS)
    med = df.groupby(["match_id", "round"])[feats].transform("median")
    rel = (df[feats] - med).add_prefix("rel_")
    return pd.concat([df.drop(columns=[c for c in df.columns if c.startswith("rel_")]), rel], axis=1)


def feature_list(mode=None) -> list[str]:
    mode = mode or config.design()["feature_mode"]
    raw = list(FEATURE_DESCRIPTIONS)
    rel = [f"rel_{f}" for f in raw]
    return {"raw": raw, "relative": rel, "both": raw + rel}[mode]


def describe(f: str) -> str:
    if f.startswith("rel_"):
        return f"[round'daki oyunculara göre fark] {FEATURE_DESCRIPTIONS.get(f[4:], f[4:])}"
    return FEATURE_DESCRIPTIONS.get(f, f)


def run(lg):
    from concurrent.futures import ProcessPoolExecutor
    manifest = json.loads((config.RAW_DIR / "sample_manifest.json").read_text(encoding="utf-8"))
    jobs = [(config.RAW_DIR / f / f"{m}.parquet", config.RAW_DIR / f / f"{m}.json", f, m)
            for f, ids in manifest.items() for m in ids]
    jobs = [j for j in jobs if j[0].exists()]
    all_rows = []
    with ProcessPoolExecutor(max_workers=config.N_WORKERS) as ex:
        for job, rows in zip(jobs, ex.map(_safe_extract, jobs)):
            if rows is None:
                lg.warning(f"{job[2]}/{job[3]}: çıkarım HATASI, atlandı")
                continue
            npl = len({r["steamid"] for r in rows})
            lg.info(f"{job[2]}/{job[3]}: {len(rows)} oyuncu-round, {npl} oyuncu, "
                    f"{len({r['steamid'] for r in rows if r['label']})} hileci")
            all_rows.extend(rows)
    out = add_relative(pd.DataFrame(all_rows))
    out.to_csv(config.PROCESSED_DIR / "player_round_features.csv.gz", index=False)
    pd.Series(FEATURE_DESCRIPTIONS, name="aciklama").rename_axis("feature").to_csv(
        config.PROCESSED_DIR / "feature_dictionary.csv")
    pm = out.groupby(["match_id", "steamid"])["label"].first()
    lg.info(f"Toplam {len(out)} oyuncu-round, {len(pm)} oyuncu-maç ({int(pm.sum())} hileci), "
            f"{out.match_id.nunique()} maç, {len(FEATURE_DESCRIPTIONS)} aday feature")
    lg.info(f"Eksik oranları:\n{out[list(FEATURE_DESCRIPTIONS)].isna().mean().round(3).loc[lambda s: s > 0].to_string()}")
    record("round_features", {"n_rows": len(out), "n_player_matches": len(pm), "n_cheaters": int(pm.sum()),
                              "n_matches": int(out.match_id.nunique())})
    remember("Faz 2 / Adım 3 — Round bazlı feature çıkarımı",
             f"{out.match_id.nunique()} maçtan {len(out)} oyuncu-round örneği ({len(pm)} oyuncu-maç, "
             f"{int(pm.sum())} hileci) ve {len(FEATURE_DESCRIPTIONS)} aday feature. Yeni aile: nişangah–düşman "
             f"açısı (görünmeyen düşman takibi <{TRACK_DEG:.0f}°, prefire hatası, hedefe varma süresi <{TARGET_DEG:.0f}°). "
             f"Round = freeze bitişi → total_rounds_played artışı; <5 sn round ve <3 sn canlı kalınan "
             f"oyuncu-round'lar atıldı. Çıktı: data/processed/player_round_features.csv.gz")


def _safe_extract(job):
    try:
        return extract_match(*job)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        return None
