"""신뢰성 분석 핵심 로직: 로우데이터 → 네바다 차트 → 와이블(MLE·순위회귀).

화면(Streamlit)과 분리해 두어 단독 테스트가 가능하다.
시간 단위: 'time' 기준은 개월, 'km' 기준은 주행거리 구간(구간 폭 band 단위).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gamma as gamma_fn

_YM_RE = re.compile(r"^(\d{4})\s*(?:[-./년]|)\s*(\d{1,2})")


# ------------------------------------------------------------------ 파싱
def ym_of(v):
    """날짜 비슷한 값을 '연*12+월-1' 정수로. 인식 불가면 None."""
    if v is None:
        return None
    if not isinstance(v, str):
        try:
            if pd.isna(v):
                return None
        except (TypeError, ValueError):
            return None
    if isinstance(v, (datetime, date, pd.Timestamp)):
        return v.year * 12 + v.month - 1
    if isinstance(v, (int, float, np.integer, np.floating)):
        x = float(v)
        if 20000 < x < 80000:  # 엑셀 날짜 일련번호
            d = datetime(1899, 12, 30) + timedelta(days=x)
            return d.year * 12 + d.month - 1
        s = str(int(round(x)))
        if not re.fullmatch(r"\d{6}|\d{8}", s):
            return None
        v = s
    s = str(v).strip()
    if not s:
        return None
    if re.fullmatch(r"\d{5}", s) and 20000 < int(s) < 80000:
        d = datetime(1899, 12, 30) + timedelta(days=int(s))
        return d.year * 12 + d.month - 1
    m = _YM_RE.match(s)
    if not m:
        return None
    y, mo = int(m.group(1)), int(m.group(2))
    if y < 1990 or y > 2100 or mo < 1 or mo > 12:
        return None
    return y * 12 + mo - 1


def ym_label(i: int) -> str:
    return f"{int(i) // 12}-{int(i) % 12 + 1:02d}"


def num(v) -> float:
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    try:
        return float(str(v).replace(",", "").replace("km", "").replace("KM", "").strip())
    except ValueError:
        return float("nan")


def classify(df: pd.DataFrame) -> str:
    """표의 헤더로 판매량 표('sales')인지 RO 표('ro')인지 구분."""
    if df.empty:
        return "sales"
    head = " ".join(str(x) for x in df.iloc[0].tolist())
    if "수리" in head and any(k in head for k in ("판매", "생산", "주행")):
        return "ro"
    if any(k in head for k in ("대수", "판매량", "수량")):
        return "sales"
    return "ro" if df.shape[1] >= 4 else "sales"


def text_to_frame(text: str) -> pd.DataFrame:
    """붙여넣은 텍스트(탭 또는 쉼표 구분)를 헤더 없는 표로."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t") if "\t" in line else line.split(",")
        rows.append([p.strip().strip('"') for p in parts])
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def parse_sales(df: pd.DataFrame):
    """→ ({판매월: 판매대수}, 건너뛴 줄 수)"""
    rows = df.values.tolist() if not df.empty else []
    mi, qi = 0, 1
    start = 0
    if rows and ym_of(rows[0][0]) is None:
        start = 1
        for i, h in enumerate(rows[0]):
            h = str(h)
            if re.search(r"대수|수량|판매량", h):
                qi = i
            elif re.search(r"년월|월|일", h):
                mi = i
    sales: dict[int, float] = {}
    skipped = 0
    for r in rows[start:]:
        ym = ym_of(r[mi]) if mi < len(r) else None
        q = num(r[qi]) if qi < len(r) else float("nan")
        if ym is None or not (q > 0):
            skipped += 1
            continue
        sales[ym] = sales.get(ym, 0) + q
    return sales, skipped


def parse_ro(df: pd.DataFrame):
    """→ (RO DataFrame[prod, sale, repair, km, c1, c2, c3], 건너뛴 줄 수)"""
    idx = dict(prod=0, sale=1, repair=2, km=3, c1=4, c2=5, c3=6)
    start = 0
    if not df.empty:
        first = df.iloc[0].tolist()
        if re.search(r"수리|판매|생산|주행", " ".join(map(str, first))) and ym_of(first[2] if len(first) > 2 else None) is None:
            start = 1
            for i, h in enumerate(first):
                h = str(h)
                if "대분류" in h:
                    idx["c1"] = i
                elif "중분류" in h:
                    idx["c2"] = i
                elif "소분류" in h:
                    idx["c3"] = i
                elif "생산" in h:
                    idx["prod"] = i
                elif "판매" in h:
                    idx["sale"] = i
                elif "수리" in h:
                    idx["repair"] = i
                elif "주행" in h:
                    idx["km"] = i
    body = df.iloc[start:] if not df.empty else df

    def col(name):
        i = idx[name]
        if body.empty or i >= body.shape[1]:
            return pd.Series([None] * len(body), index=body.index, dtype=object)
        return body.iloc[:, i]

    out = pd.DataFrame(
        {
            "prod": pd.to_numeric(col("prod").map(ym_of), errors="coerce"),
            "sale": pd.to_numeric(col("sale").map(ym_of), errors="coerce"),
            "repair": pd.to_numeric(col("repair").map(ym_of), errors="coerce"),
            "km": col("km").map(num),
            "c1": col("c1").fillna("").astype(str).str.strip(),
            "c2": col("c2").fillna("").astype(str).str.strip(),
            "c3": col("c3").fillna("").astype(str).str.strip(),
        }
    )
    total = len(out)
    out = out.dropna(subset=["sale", "repair"]).copy()
    out["sale"] = out["sale"].astype(int)
    out["repair"] = out["repair"].astype(int)
    return out.reset_index(drop=True), total - len(out)


def auto_cutoff(sales: dict, ro: pd.DataFrame) -> int:
    cands = list(sales.keys())
    if len(ro):
        cands.append(int(ro["repair"].max()))
    return max(cands)


# ------------------------------------------------------------------ 네바다 차트
@dataclass
class Chart:
    mode: str
    cutoff: int
    cohorts: pd.DataFrame  # label,s,ship,tf,rem,w,age
    keys: list
    cells: pd.DataFrame  # index=판매월, columns=keys
    fail: dict
    susp: dict
    warn: list = field(default_factory=list)
    drop: dict = field(default_factory=dict)
    used: int = 0
    max_age: float = 0.0
    band: float = 1.0
    kpm: float = 0.0


def band_label(k: int, band: float) -> str:
    return f"{band * (k - 1):,.0f}~{band * k:,.0f}"


def build_chart(sales, ro, mode="time", cutoff=None, band=2000.0, kpm=1000.0, f1="", f2="", f3="") -> Chart:
    warn: list[str] = []
    drop = dict(filtered=0, no_sales=0, neg=0, after_cut=0, no_km=0)
    C = auto_cutoff(sales, ro) if cutoff is None else int(cutoff)
    months = sorted(s for s in sales if s <= C)
    for s in sorted(sales):
        if s > C:
            warn.append(f"{ym_label(s)} 판매분은 관측 종료월({ym_label(C)}) 이후라 제외했습니다.")
    df = ro
    mask = pd.Series(True, index=df.index)
    if f1:
        mask &= df["c1"] == f1
    if f2:
        mask &= df["c2"] == f2
    if f3:
        mask &= df["c3"] == f3
    drop["filtered"] = int((~mask).sum())
    df = df[mask]
    ok = df["sale"].isin(months)
    drop["no_sales"] = int((~ok).sum())
    df = df[ok]
    neg = (df["repair"] - df["sale"]) < 0
    drop["neg"] = int(neg.sum())
    df = df[~neg]
    after = df["repair"] > C
    drop["after_cut"] = int(after.sum())
    df = df[~after]
    if mode == "time":
        df = df.assign(rk=df["repair"], k=df["repair"] - df["sale"] + 1)
    else:
        nokm = ~(df["km"] >= 0)
        drop["no_km"] = int(nokm.sum())
        df = df[~nokm]
        k = np.maximum(1, np.ceil(df["km"] / band)).astype(int)
        df = df.assign(rk=k, k=k)
    df = df.astype({"rk": int, "k": int})
    used = len(df)
    fail = {int(k): int(v) for k, v in df.groupby("k").size().items()}
    fbs = df.groupby("sale").size().to_dict()
    if not months:
        keys = []
    elif mode == "time":
        keys = list(range(months[0], C + 1))
    else:
        keys = list(range(1, (int(df["rk"].max()) if used else 1) + 1))
    if used:
        cells = df.groupby(["sale", "rk"]).size().unstack(fill_value=0)
    else:
        cells = pd.DataFrame()
    cells = cells.reindex(index=months, columns=keys, fill_value=0)

    rows, susp, max_age = [], {}, 0.0
    for s in months:
        ship = float(sales[s])
        tf = int(fbs.get(s, 0))
        rem = ship - tf
        if rem < 0:
            warn.append(f"{ym_label(s)}: 고장 합계가 판매대수보다 큽니다. 중도절단을 0으로 처리했습니다.")
            rem = 0.0
        w = C - s + 1
        age = float(w) if mode == "time" else w * kpm / band
        rows.append(dict(label=ym_label(s), s=s, ship=ship, tf=tf, rem=rem, w=w, age=age))
        if rem > 0:
            susp[age] = susp.get(age, 0.0) + rem
        max_age = max(max_age, age)
    cohorts = pd.DataFrame(rows, columns=["label", "s", "ship", "tf", "rem", "w", "age"])
    return Chart(mode, C, cohorts, keys, cells, fail, susp, warn, drop, used, max_age, band, kpm)


def nevada_frame(ch: Chart) -> pd.DataFrame:
    """행 = 판매년월, 둘째 열 = 판매대수, 열 = 수리년월(또는 주행거리 구간)."""
    time = ch.mode == "time"
    labels = [ym_label(k) if time else band_label(k, ch.band) for k in ch.keys]
    rows = []
    for _, c in ch.cohorts.iterrows():
        row = {"판매대수": c["ship"]}
        for k, lab in zip(ch.keys, labels):
            v = float(ch.cells.loc[c["s"], k])
            if time and k < c["s"]:
                row[lab] = np.nan
            elif (not time) and v == 0 and (k - 1) >= c["age"]:
                row[lab] = np.nan
            else:
                row[lab] = v
        row["누적고장"] = c["tf"]
        row["중도절단"] = c["rem"]
        row["불량률"] = c["tf"] / c["ship"] if c["ship"] else np.nan
        row["관측(개월)" if time else "가정 주행거리(km)"] = c["w"] if time else c["w"] * ch.kpm
        rows.append(row)
    df = pd.DataFrame(rows, index=ch.cohorts["label"].tolist())
    df.index.name = "판매\\수리" if time else "판매\\주행거리(km)"
    tot = {"판매대수": ch.cohorts["ship"].sum()}
    for k, lab in zip(ch.keys, labels):
        tot[lab] = float(ch.cells[k].sum())
    tot["누적고장"] = ch.cohorts["tf"].sum()
    tot["중도절단"] = ch.cohorts["rem"].sum()
    tot["불량률"] = tot["누적고장"] / tot["판매대수"] if tot["판매대수"] else np.nan
    df.loc["합계"] = pd.Series(tot)
    return df


def weibull_input_frame(ch: Chart, unit_scale: float) -> pd.DataFrame:
    times = sorted(set(ch.fail) | set(ch.susp))
    return pd.DataFrame(
        {
            ("경과(개월)" if ch.mode == "time" else "주행거리 상한(km)"): [round(t * unit_scale) if ch.mode == "km" else t for t in times],
            "고장": [ch.fail.get(t, 0) for t in times],
            "중도절단": [ch.susp.get(t, 0) for t in times],
        }
    )


# ------------------------------------------------------------------ 와이블
def _negll(p, k, d, c, s):
    a, b = p
    if abs(a) > 4 or b < -6 or b > 16:
        return 1e12
    beta, eta = math.exp(a), math.exp(b)
    h0 = ((k - 1) / eta) ** beta
    h1 = (k / eta) ** beta
    q = -np.expm1(-(h1 - h0))
    if np.any(q <= 0):
        return 1e12
    ll = float(np.sum(d * (-h0 + np.log(q)))) - float(np.sum(s * (c / eta) ** beta))
    return -ll if math.isfinite(ll) else 1e12


def rank_regression(fail: dict, susp: dict) -> dict:
    """Johnson 보정 순위 + Benard 중앙순위로 회귀(참고용)."""
    times = sorted(set(fail) | set(susp))
    N = sum(fail.values()) + sum(susp.values())
    pos, prev, pts = 0.0, 0.0, []
    for t in times:
        d = fail.get(t, 0)
        s = susp.get(t, 0)
        for _ in range(int(d)):
            rr = N - pos
            prev = prev + (N + 1 - prev) / (1 + rr)
            pos += 1
        if d > 0:
            pts.append((t, (prev - 0.3) / (N + 0.4)))
        pos += s
    out = dict(pts=pts, beta=float("nan"), eta=float("nan"), r2=float("nan"))
    if len(pts) >= 2:
        x = np.log([p[0] for p in pts])
        y = np.log(-np.log(1 - np.array([p[1] for p in pts])))
        sxx = float(np.sum((x - x.mean()) ** 2))
        if sxx > 0:
            m = float(np.sum((x - x.mean()) * (y - y.mean())) / sxx)
            c = float(y.mean() - m * x.mean())
            syy = float(np.sum((y - y.mean()) ** 2))
            r = float(np.sum((x - x.mean()) * (y - y.mean())))
            out.update(beta=m, eta=math.exp(-c / m) if m != 0 else float("nan"), r2=(r * r / (sxx * syy)) if syy > 0 else 1.0)
    return out


def cdf(t, beta, eta):
    return 1 - math.exp(-((t / eta) ** beta))


def quant(p, beta, eta):
    return eta * (-math.log(1 - p)) ** (1 / beta)


def fit_weibull(fail: dict, susp: dict) -> dict:
    total_f = sum(fail.values())
    if len(fail) < 2:
        return dict(error="고장 데이터가 없습니다. 분류 필터나 관측 종료월을 확인하세요." if total_f < 1 else "서로 다른 경과 시점의 고장이 최소 2개 필요합니다.")
    k = np.array(sorted(fail), dtype=float)
    d = np.array([fail[x] for x in sorted(fail)], dtype=float)
    c = np.array(sorted(susp), dtype=float)
    s = np.array([susp[x] for x in sorted(susp)], dtype=float)
    rr = rank_regression(fail, susp)
    max_t = max(list(k) + list(c)) if len(c) else max(k)
    x0 = [0.0, math.log(max_t * 3)]
    if 0.1 < rr["beta"] < 20 and math.isfinite(rr["eta"]) and rr["eta"] > 0:
        x0 = [math.log(rr["beta"]), math.log(rr["eta"])]
    f = lambda p: _negll(p, k, d, c, s)  # noqa: E731
    best = minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-11, maxiter=4000))
    for _ in range(4):
        nb = minimize(f, best.x, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-11, maxiter=4000, initial_simplex=None))
        if nb.fun < best.fun - 1e-10:
            best = nb
        else:
            break
    a, b = float(best.x[0]), float(best.x[1])
    beta, eta = math.exp(a), math.exp(b)
    h, f0 = 5e-3, float(best.fun)
    fxx = (f([a + h, b]) - 2 * f0 + f([a - h, b])) / h**2
    fyy = (f([a, b + h]) - 2 * f0 + f([a, b - h])) / h**2
    fxy = (f([a + h, b + h]) - f([a + h, b - h]) - f([a - h, b + h]) + f([a - h, b - h])) / (4 * h * h)
    det = fxx * fyy - fxy * fxy
    out = dict(beta=beta, eta=eta, rr=rr, total_f=total_f, nll=f0, cov=None, beta_ci=None, eta_ci=None, b10_ci=None,
               at_bound=bool(abs(a) > 3.95 or b < -5.9 or b > 15.9))
    if det > 0 and fxx > 0:
        caa, cbb, cab = fyy / det, fxx / det, -fxy / det
        out["cov"] = (caa, cbb, cab)
        z = 1.959964
        sa, sb = math.sqrt(caa), math.sqrt(cbb)
        out["beta_ci"] = (math.exp(a - z * sa), math.exp(a + z * sa))
        out["eta_ci"] = (math.exp(b - z * sb), math.exp(b + z * sb))
        L = math.log(-math.log(0.9))
        ga = -math.exp(-a) * L
        v = ga * ga * caa + cbb + 2 * ga * cab
        if v > 0:
            lt = b + math.exp(-a) * L
            sv = math.sqrt(v)
            out["b10_ci"] = (math.exp(lt - z * sv), math.exp(lt + z * sv))
    out["b10"] = quant(0.1, beta, eta)
    out["b50"] = quant(0.5, beta, eta)
    out["mttf"] = eta * float(gamma_fn(1 + 1 / beta))
    return out


def predict_extra(cohorts: pd.DataFrame, beta: float, eta: float, m: float) -> float:
    tot = 0.0
    for _, r in cohorts.iterrows():
        if r["rem"] <= 0:
            continue
        h0 = (r["age"] / eta) ** beta
        h1 = ((r["age"] + m) / eta) ** beta
        tot += r["rem"] * (1 - math.exp(-(h1 - h0)))
    return tot


# ------------------------------------------------------------------ 샘플
def sample_data(seed: int = 11):
    """정답 β=1.8, η=40(개월)인 가상 판매량·RO 데이터."""
    rng = np.random.default_rng(seed)
    beta, eta, N = 1.8, 40.0, 12
    ships = [1200, 1100, 1350, 1000, 1250, 1400, 1150, 1300, 1500, 1250, 1100, 1350]
    base = 2025 * 12 + 11
    classes = [("엔진", "오일계통", "오일누유", 0.3), ("엔진", "냉각계통", "워터펌프", 0.2), ("전장", "센서", "O2센서", 0.2),
               ("섀시", "서스펜션", "쇼크업소버", 0.15), ("전장", "램프", "헤드램프", 0.15)]
    probs = np.array([c[3] for c in classes])
    sales_rows, ro_rows = [], []
    for r in range(N):
        s = base + r
        sy, sm = s // 12, s % 12 + 1
        sales_rows.append((f"{sy}-{sm:02d}", ships[r]))
        age = N - r
        for k in range(1, age + 1):
            p = math.exp(-(((k - 1) / eta) ** beta)) - math.exp(-((k / eta) ** beta))
            n = int(rng.poisson(ships[r] * p))
            for _ in range(n):
                sd = int(rng.integers(1, 29))
                rs = s + k - 1
                ry, rm = rs // 12, rs % 12 + 1
                rd = int(rng.integers(1, 29))
                km = round(((k - 1) + rng.random()) * 1100 * (0.6 + 0.8 * rng.random()))
                c = classes[int(rng.choice(len(classes), p=probs))]
                prod = date(sy, sm, sd) - timedelta(days=int(rng.integers(20, 60)))
                ro_rows.append((prod.isoformat(), f"{sy}-{sm:02d}-{sd:02d}", f"{ry}-{rm:02d}-{rd:02d}", km, c[0], c[1], c[2]))
    sales = pd.DataFrame([("판매년월", "판매대수")] + sales_rows)
    ro = pd.DataFrame([("생산일", "판매일", "수리일", "주행거리", "검토대분류", "검토중분류", "검토소분류")] + ro_rows)
    return sales, ro
