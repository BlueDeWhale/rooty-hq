"""Rooty HQ: how many orders will each A&W outlet get tomorrow, hour by hour?

IMPORTANT: every sale in this file is SIMULATED. We made up the patterns
(rain, payday, Puasa, school holiday) so the demo has something to learn from.
The accuracy below only shows that the method works. It says nothing about A&W.
With A&W's real sales data, replace make_sales() and run the same steps again.

Steps: 1) make 2 years of sales  2) hide the last 8 weeks  3) train on the rest
       4) test on the hidden weeks  5) save the trees for the web page (model.json)
Run:   pip install lightgbm pandas numpy   then   python rooty_forecast.py
"""
import json
import numpy as np, pandas as pd, lightgbm as lgb

rng = np.random.default_rng(7)
HOURS = list(range(10, 22))                       # 10am to 9pm (last hour starts 9pm)
OUTLETS = {1: ("mall", 280), 2: ("mall", 240), 3: ("drive", 230), 4: ("office", 250), 5: ("mall", 220)}
CURVE = {  # share of a day's orders in each hour
    "mall":   [3, 6, 12, 13, 9, 7, 7, 8, 10, 11, 9, 5],
    "drive":  [5, 7, 11, 10, 6, 5, 7, 11, 13, 11, 8, 6],
    "office": [6, 11, 20, 18, 7, 5, 6, 8, 8, 6, 3, 2]}
DOW = {"mall": [.86, .85, .88, .92, 1.08, 1.25, 1.22], "drive": [.94, .93, .95, .98, 1.06, 1.08, 1.06],
       "office": [1.08, 1.10, 1.10, 1.08, 1.04, .72, .62]}
CATS = ["burger", "coney", "chicken", "fries", "rice", "rootbeer", "drink", "dessert"]
UNITS = [.24, .30, .22, .52, .16, .55, .26, .12]  # units per order on a normal day
PARTS = {0: (10, 11), 1: (11, 15), 2: (15, 18), 3: (18, 22)}   # morning, lunch, afternoon, evening
FEATS = ["outlet", "dow", "hour", "rain", "payday", "season"]
FEATS2 = ["outlet", "dow", "part", "rain", "payday", "season", "cat"]

def season(d):                                    # 0 normal, 1 Puasa, 2 school holiday
    d = pd.Timestamp(d)
    if pd.Timestamp("2025-03-02") <= d <= pd.Timestamp("2025-03-30") or pd.Timestamp("2026-02-19") <= d <= pd.Timestamp("2026-03-20"): return 1
    if pd.Timestamp("2025-05-29") <= d <= pd.Timestamp("2025-06-09") or pd.Timestamp("2026-05-23") <= d <= pd.Timestamp("2026-06-07") or d.month == 12 and d.day >= 5: return 2
    return 0

def effect(t, dow, h, rain, pay, s):              # the made-up patterns the model has to discover
    x = 1.0
    if rain: x *= {"mall": 1.14 if 15 <= h < 19 else .95, "drive": 1.30 if h >= 12 else 1.1, "office": .80 if 11 <= h < 15 else .95}[t]
    if pay:  x *= 1.10 * (1.12 if t == "mall" and dow >= 4 else 1)
    if s == 1: x *= .32 if h < 17 else .75 if h == 17 else 1.45 if h in (18, 19) else 1.15 if h == 20 else 1.7
    if s == 2: x *= {"mall": 1.22 if 11 <= h < 18 else 1.05, "drive": 1.05, "office": .90}[t]
    return x

def cat_effect(c, part, rain, pay, s):
    x = 1.0
    if c == "drink": x *= 1.55 if rain else 1
    if c == "rootbeer": x *= .85 if rain else 1
    if c == "dessert": x *= .75 if rain else 1.25 if part == 2 else 1
    if c == "rice": x *= 1.35 if part in (1, 3) else .6
    if c == "chicken": x *= (1.2 if pay else 1) * (1.35 if s == 1 else 1)
    if c == "coney": x *= 1.2 if part == 2 else 1
    return x

def make_sales():
    a, b = [], []
    for d in pd.date_range("2025-01-01", "2026-12-26"):
        rain = int(rng.random() < (.42 if d.month in (10, 11, 12, 4) else .25)); pay = int(d.day >= 25); s = season(d)
        for o, (t, base) in OUTLETS.items():
            day_luck = rng.normal(1, .06); cur = np.array(CURVE[t]) / sum(CURVE[t]); hourly = {}
            for i, h in enumerate(HOURS):
                mu = base * cur[i] * DOW[t][d.dayofweek] * effect(t, d.dayofweek, h, rain, pay, s) * day_luck
                hourly[h] = rng.poisson(mu); a.append((d, o, d.dayofweek, h, rain, pay, s, hourly[h]))
            for p, (h0, h1) in PARTS.items():
                n = sum(v for h, v in hourly.items() if h0 <= h < h1)
                for c, name in enumerate(CATS):
                    b.append((d, o, d.dayofweek, p, rain, pay, s, c, rng.poisson(n * UNITS[c] * cat_effect(name, p, rain, pay, s))))
    return (pd.DataFrame(a, columns=["date"] + FEATS + ["orders"]), pd.DataFrame(b, columns=["date"] + FEATS2 + ["units"]))

def wape(y, p): return float(np.abs(y - p).sum() / y.sum())   # average miss, as a share of real orders

def flat(model):                                  # small format the web page can run
    out = []
    for t in model.dump_model()["tree_info"]:
        nodes = []
        def walk(n):
            i = len(nodes); nodes.append(None)
            if "leaf_value" in n: nodes[i] = [round(n["leaf_value"], 4)]
            else:
                l = walk(n["left_child"]); r = walk(n["right_child"])
                nodes[i] = [n["split_feature"], round(n["threshold"], 2), l, r]
            return i
        walk(t["tree_structure"]); out.append(nodes)
    return out

if __name__ == "__main__":
    A, B = make_sales(); cut = A.date.max() - pd.Timedelta(weeks=8)
    P = dict(objective="poisson", learning_rate=.12, num_leaves=15, min_data_in_leaf=40, verbose=-1, seed=7)
    m1 = lgb.train(P, lgb.Dataset(A[A.date <= cut][FEATS], A[A.date <= cut].orders), 110)
    m2 = lgb.train(P, lgb.Dataset(B[B.date <= cut][FEATS2], B[B.date <= cut].units), 110)
    T = A[A.date > cut].copy(); T["ai"] = m1.predict(T[FEATS])
    last = A[["date", "outlet", "hour", "orders"]].rename(columns={"orders": "lastweek"}); last["date"] += pd.Timedelta(weeks=1)
    T = T.merge(last, on=["date", "outlet", "hour"]); D = T.groupby(["date", "outlet"])[["orders", "ai", "lastweek"]].sum()
    U = B[B.date > cut].copy(); U["ai"] = m2.predict(U[FEATS2]); u = U.groupby(["date", "outlet", "cat"])[["units", "ai"]].sum()
    acc = dict(day_ai=wape(D.orders, D.ai), day_lastweek=wape(D.orders, D.lastweek), hour_ai=wape(T.orders, T.ai), hour_lastweek=wape(T.orders, T.lastweek), units_ai=wape(u.units, u.ai))
    acc = {k: round(v, 4) for k, v in acc.items()}
    print("simulated rows:", len(A), "| tested on", D.index.get_level_values(0).nunique(), "hidden days"); print(acc)
    json.dump(dict(acc=acc, rows=len(A), orders=flat(m1), units=flat(m2)), open("model.json", "w"), separators=(",", ":"))
    chk = A[FEATS].drop_duplicates().sample(300, random_state=1); chk["p"] = m1.predict(chk[FEATS]); chk.to_json("check1.json", orient="records")
    chk = B[FEATS2].drop_duplicates().sample(300, random_state=1); chk["p"] = m2.predict(chk[FEATS2]); chk.to_json("check2.json", orient="records")
