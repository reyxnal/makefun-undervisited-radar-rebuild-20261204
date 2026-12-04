import json
import math
import os

# Fresh rebuild for Undervisited Radar.
# A fitted logistic ranker over spike-robust snapshot features:
# smoothed level and growth, persistence, staying-power percentiles,
# platform drift, and several 30-day projection summaries. The ranked
# list length maximises expected discounted score for the week type
# implied by the platform drift; empty weeks return an empty list.

DISCOUNT = [1.0 / math.log2(i + 2) for i in range(10)]

WEIGHTS = [0.2723, 0.1654, 0.2778, 0.4813, 0.7771, 0.3846, 0.2276, -0.1877,
           0.3575, -0.0286, -0.0212, -0.0952, 0.4007, -0.0003, -0.3744,
           0.8489, 0.386, 0.1547, 0.0003, -0.1848, 0.0767, 0.0385, -0.2699,
           0.067, -0.1286, -0.176, 0.2988, -0.6899]
BIAS = -4.5646
MEANS = [-2.5004, -2.4622, -2.3846, 0.4998, 0.4998, 0.4998, 0.4998, 0.4998,
         0.4998, 0.4998, 0.4998, 0.4998, 0.4998, 0.4998, 0.4998, -0.0003,
         -2.535, 3.4113, 0.0063, 0.1436, 8.9783, 4.6654, 8.0607, 0.0104,
         0.0156, 0.8562, 0.8521, 5.7144]
SCALES = [1.2044, 1.2355, 1.3209, 0.2903, 0.2903, 0.2903, 0.2903, 0.2903,
          0.2903, 0.2903, 0.2903, 0.2903, 0.267, 0.2903, 0.2903, 0.0191,
          1.1902, 1.5702, 0.0435, 0.3507, 1.1897, 1.4958, 1.3149, 0.0774,
          0.1001, 0.2584, 0.2877, 1.1732]


def median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def weighted_slope(ys, wexp=1.0):
    n = len(ys)
    if n < 2:
        return 0.0
    ws = [wexp ** i for i in range(n)]
    sw = sum(ws)
    mx = sum(w * i for i, w in enumerate(ws)) / sw
    my = sum(w * y for w, y in zip(ws, ys)) / sw
    den = sum(w * (i - mx) ** 2 for i, w in enumerate(ws))
    if den <= 0:
        return 0.0
    return sum(w * (i - mx) * (ys[i] - my) for i, w in enumerate(ws)) / den


def percentile_map(values):
    order = sorted(range(len(values)), key=lambda i: (values[i], i))
    out = [0.5] * len(values)
    denom = max(1, len(values) - 1)
    for rank, idx in enumerate(order):
        out[idx] = rank / denom
    return out


def platform_drift(games):
    ratios = []
    for g in games:
        daily = g.get("daily_visits") or []
        if (g.get("visits") or 0) >= 25000 and len(daily) >= 14:
            early = sum(daily[:7])
            if early > 0:
                ratios.append(sum(daily[-7:]) / early)
    if not ratios:
        return 0.0
    drift = median(ratios) ** (1.0 / 7.0) - 1.0
    return max(-0.05, min(0.05, drift))


def build_rows(games):
    drift = platform_drift(games)
    rows = []
    for g in games:
        visits = float(g.get("visits") or 0)
        if visits >= 25000 or g.get("id") is None:
            continue
        daily = [float(v) for v in (g.get("daily_visits") or [])]
        active = daily[:]
        while active and active[0] == 0:
            active = active[1:]
        if not active:
            active = [0.0]
        clean = []
        for i, v in enumerate(active):
            if i == 0:
                clean.append(v)
            else:
                prior = median(active[max(0, i - 5):i])
                clean.append(min(v, max(20.0, 4.0 * prior)))
        smooth = [median(clean[max(0, j - 2):j + 1]) for j in range(len(clean))]
        ys = [math.log1p(x) for x in smooth]
        peak = max(smooth) if smooth else 0.0
        level = median(smooth[-3:])
        rows.append({
            "id": str(g["id"]),
            "visits": visits,
            "drift": drift,
            "level": level,
            "last": clean[-1],
            "mean3": sum(clean[-3:]) / min(3, len(clean)),
            "mean7": sum(clean[-7:]) / min(7, len(clean)),
            "slope": weighted_slope(ys),
            "slope_r": weighted_slope(ys[-7:]),
            "slope_w": weighted_slope(ys, 1.25),
            "pers": (sum(1 for v in smooth if v >= 0.45 * peak) / len(smooth)) if peak else 0.0,
            "fav": float(g.get("favorites") or 0) / max(1.0, visits),
            "ses": float(g.get("avg_session_min") or 0),
            "alen": len(active),
            "recent": sum(clean[-3:]),
            "sum14": sum(daily),
        })
    for key in ("level", "last", "mean3", "mean7", "slope", "slope_r",
                "slope_w", "pers", "fav", "ses", "recent", "sum14"):
        pct = percentile_map([r[key] for r in rows])
        for i, r in enumerate(rows):
            r[key + "_p"] = pct[i]
    for r in rows:
        r["stay"] = 0.55 * r["fav_p"] + 0.45 * r["ses_p"]
        for name, decay in (("sim_a", 0.75), ("sim_b", 0.9), ("sim_c", 0.97)):
            lvl = max(r["level"], 0.5)
            total = r["visits"]
            rate = max(-0.12, min(0.22, r["slope"] * r["alen"] / (r["alen"] + 3)))
            for _ in range(30):
                total += lvl
                rate = r["drift"] + (rate - r["drift"]) * decay
                lvl *= math.exp(max(-0.15, min(0.25, rate)))
            r[name] = math.log(max(total / 100000.0, 1e-6))
        r["flat30"] = math.log(max((r["visits"] + 30 * r["level"]) / 100000.0, 1e-6))
        r["need"] = math.log(max((100000.0 - r["visits"]) / max(1.0, 30 * r["level"]), 1e-6))
        r["stay_slope"] = r["stay"] * r["slope"]
        r["short"] = 1.0 if r["alen"] <= 5 else 0.0
        r["level30"] = math.log1p(r["level"] * 30 + r["visits"])
    return rows, drift


def feature_vector(r):
    keys = ["sim_a", "sim_b", "sim_c", "level_p", "mean3_p", "mean7_p",
            "slope_p", "slope_r_p", "slope_w_p", "pers_p", "fav_p", "ses_p",
            "stay", "recent_p", "sum14_p", "drift", "flat30", "need",
            "stay_slope", "short", "level30"]
    vec = [r[k] for k in keys]
    vec += [math.log1p(r["level"]), math.log1p(r["visits"]), r["slope"],
            r["slope_r"], r["pers"], r["alen"] / 14.0,
            math.log1p(r["visits"] / max(1, r["alen"]))]
    return vec


def predict(games):
    rows, drift = build_rows(games)
    if not rows:
        return []
    scored = []
    for r in rows:
        vec = feature_vector(r)
        z = BIAS + sum(w * ((v - m) / s)
                       for w, v, m, s in zip(WEIGHTS, vec, MEANS, SCALES))
        scored.append((sigmoid(z), r["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [s[0] for s in scored]
    if len(scored) <= 3:
        return [scored[0][1]]
    if drift < -0.018 and probs[0] < 0.20:
        return []
    expected = 10 if drift > 0.008 else 5 if drift > -0.004 else 3
    best_len = 1
    best_val = -1.0
    for length in range(1, 11):
        denom = sum(DISCOUNT[:max(length, expected)])
        val = sum(probs[i] * DISCOUNT[i] for i in range(length)) / denom
        if val > best_val:
            best_val = val
            best_len = length
    return [s[1] for s in scored[:best_len]]


def main():
    os.makedirs("/output", exist_ok=True)
    try:
        names = sorted(os.listdir("/input"))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        with open(os.path.join("/input", name), "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        games = payload.get("games", []) if isinstance(payload, dict) else []
        ranked = predict(games)
        out_name = name[:-3] + ".out"
        with open(os.path.join("/output", out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
