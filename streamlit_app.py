"""신뢰성 분석 (Streamlit): 차량 판매량 + RO 정보 → 네바다 차트 → 와이블 분석.

실행:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import csv
import io
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import reliability_core as rc

st.set_page_config(page_title="신뢰성 분석 – 네바다 차트·와이블", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ 입력
@st.cache_data(show_spinner=False)
def read_tables(name: str, data: bytes) -> list[pd.DataFrame]:
    """업로드 파일 하나에서 표(시트)들을 읽는다. 헤더 없는 원본 그대로."""
    tables: list[pd.DataFrame] = []
    if name.lower().endswith((".xlsx", ".xlsm")):
        sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, dtype=object)
        for df in sheets.values():
            df = df.dropna(how="all")
            if len(df):
                tables.append(df.reset_index(drop=True))
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp949", errors="replace")
        first = text.splitlines()[0] if text.strip() else ""
        delim = "\t" if "\t" in first else ","
        rows = [r for r in csv.reader(io.StringIO(text), delimiter=delim) if any(c.strip() for c in r)]
        if rows:
            tables.append(pd.DataFrame(rows))
    return tables


@st.cache_data(show_spinner=False)
def make_sample():
    return rc.sample_data()


@st.cache_data(show_spinner=False)
def parse_all(sales_df: pd.DataFrame, ro_df: pd.DataFrame):
    sales, s_skip = rc.parse_sales(sales_df)
    ro, r_skip = rc.parse_ro(ro_df)
    return sales, s_skip, ro, r_skip


def fmt_ym_input(text: str):
    if not text.strip():
        return None
    return rc.ym_of(text.strip())


def g(x: float) -> str:
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:,.2f}"


def pct(x: float) -> str:
    if not math.isfinite(x):
        return "-"
    p = x * 100
    return f"{p:.1f}%" if p >= 10 else (f"{p:.2f}%" if p >= 1 else f"{p:.3f}%")


def ci_text(ci, scale=1.0):
    return f"95% CI {g(ci[0] * scale)} ~ {g(ci[1] * scale)}" if ci else None


# ------------------------------------------------------------------ 표 스타일
def style_nevada(df: pd.DataFrame, n_cohorts: int, count_cols: list[str]):
    vmax = max(1.0, float(np.nanmax(df.loc[df.index[:n_cohorts], count_cols].to_numpy(dtype=float))) if count_cols else 1.0)

    def shade(v):
        if pd.isna(v):
            return "background-color: rgba(128,128,128,0.18)"
        if v > 0:
            return f"background-color: rgba(37,99,235,{0.10 + 0.55 * min(1.0, v / vmax):.2f})"
        return "color: rgba(128,128,128,0.7)"

    rate_col = "불량률"
    num_cols = [c for c in df.columns if c != rate_col]
    sty = df.style.format("{:,.0f}", subset=num_cols, na_rep="").format("{:.2%}", subset=[rate_col], na_rep="")
    mapper = getattr(sty, "map", None) or sty.applymap
    sty = mapper(shade, subset=pd.IndexSlice[df.index[:n_cohorts], count_cols])
    return sty


# ------------------------------------------------------------------ 확률지
def probability_plot(ch: rc.Chart, fit: dict, scale: float, xlabel: str) -> go.Figure:
    rr = fit["rr"]
    pts = rr["pts"]
    beta, eta = fit["beta"], fit["eta"]
    yv = lambda F: math.log(-math.log(1 - F))  # noqa: E731
    tlo = 0.5
    thi = min(max(ch.max_age * 2, eta * 1.5), ch.max_age * 100)
    ts = np.geomspace(tlo, thi, 60)
    fig = go.Figure()
    if math.isfinite(rr["beta"]) and rr["beta"] > 0:
        fig.add_trace(go.Scatter(x=ts * scale, y=rr["beta"] * (np.log(ts) - math.log(rr["eta"])), mode="lines",
                                 name="순위회귀선", line=dict(color="#e8631a", dash="dash", width=2)))
    fig.add_trace(go.Scatter(x=ts * scale, y=beta * (np.log(ts) - math.log(eta)), mode="lines", name="MLE 적합선",
                             line=dict(color="#2563eb", width=3)))
    fig.add_trace(go.Scatter(x=[p[0] * scale for p in pts], y=[yv(p[1]) for p in pts], mode="markers",
                             name="중앙순위 점", marker=dict(size=9, color="white", line=dict(color="#444", width=2))))
    pys = [yv(p[1]) for p in pts]
    ymin = max(-11.0, min(min(pys) - 1, beta * (0 - math.log(eta)) - 0.3))
    ymax = min(1.93, max(1.0, max(pys) + 0.9))
    if ymin > -3:
        ymin = -3.0
    ticks = [p for p in (0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.632, 0.8, 0.9, 0.95, 0.99, 0.999)
             if ymin <= yv(p) <= ymax]
    fig.update_layout(
        height=460, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2),
        xaxis=dict(type="log", title=xlabel, range=[math.log10(tlo * scale), math.log10(thi * scale)], gridcolor="rgba(128,128,128,0.25)"),
        yaxis=dict(title="누적 불량률 F(t) %", range=[ymin, ymax], tickmode="array", tickvals=[yv(p) for p in ticks],
                   ticktext=[("63.2" if p == 0.632 else f"{p * 100:g}") for p in ticks], gridcolor="rgba(128,128,128,0.25)"),
    )
    return fig


# ------------------------------------------------------------------ 화면
st.title("신뢰성 분석 · 네바다 차트 → 와이블")
st.caption("차량 판매량과 RO(수리) 정보로 네바다 차트를 만들고, 와이블 수명 분포를 추정합니다.")

with st.sidebar:
    st.header("1. 데이터")
    source = st.radio("입력 방식", ["샘플 데이터", "파일 업로드", "붙여넣기"], index=0)

sales_df = ro_df = None
notes: list[str] = []

if source == "샘플 데이터":
    sales_df, ro_df = make_sample()
elif source == "파일 업로드":
    types = ["xlsx", "xlsm", "csv", "txt", "tsv"]

    def pick(f, want):
        """업로드 파일에서 want('sales'|'ro')에 맞는 표를 고른다(엑셀 여러 시트면 헤더로 구분, 없으면 첫 시트)."""
        tabs = read_tables(f.name, f.getvalue())
        if not tabs:
            return None
        for t in tabs:
            if rc.classify(t) == want:
                return t
        return tabs[0]

    f_sales = st.sidebar.file_uploader("차량 판매량 파일 (판매년월, 판매대수)", type=types, key="up_sales")
    f_ro = st.sidebar.file_uploader("RO 정보 파일 (생산일, 판매일, 수리일, 주행거리, 검토 대/중/소분류)", type=types, key="up_ro")
    for f, want, label in ((f_sales, "sales", "차량 판매량"), (f_ro, "ro", "RO 정보")):
        if f is None:
            continue
        try:
            t = pick(f, want)
            if t is None:
                st.sidebar.error(f"{f.name}: 내용이 비어 있습니다")
                continue
            if rc.classify(t) != want:
                st.sidebar.warning(f"{f.name}: 헤더가 {label} 형식과 달라 보입니다. 파일을 바꿔 올리지 않았는지 확인하세요.")
            if want == "sales":
                sales_df = t
            else:
                ro_df = t
            notes.append(f"{label}: {f.name} ({len(t):,}행)")
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"{f.name}: 읽지 못했습니다 ({e})")
else:
    st.subheader("① 로우데이터 붙여넣기")
    c1, c2 = st.columns(2)
    t_sales = c1.text_area("차량 판매량 (판매년월, 판매대수)", height=180, placeholder="판매년월\t판매대수\n2025-12\t1200")
    t_ro = c2.text_area("RO 정보 (생산일, 판매일, 수리일, 주행거리, 검토대/중/소분류)", height=180, placeholder="엑셀에서 헤더 포함 복사")
    if t_sales.strip():
        sales_df = rc.text_to_frame(t_sales)
    if t_ro.strip():
        ro_df = rc.text_to_frame(t_ro)

if sales_df is None or ro_df is None or sales_df.empty or ro_df.empty:
    st.info("차량 판매량과 RO 정보를 각각 넣으면 분석이 시작됩니다. 왼쪽에서 '샘플 데이터'를 고르면 바로 확인할 수 있습니다.")
    st.stop()

sales, s_skip, ro, r_skip = parse_all(sales_df, ro_df)
if not sales or ro.empty:
    st.error("판매량 또는 RO 정보에서 날짜·수량을 인식하지 못했습니다. 헤더와 날짜 형식(예: 2025-12-03)을 확인하세요.")
    st.stop()

# ---- 사이드바: 분석 조건
with st.sidebar:
    st.header("2. 분석 조건")
    mode_label = st.selectbox("분석 기준(네바다 열)", ["수리년월 (경과 개월)", "주행거리 (km)"])
    mode = "time" if mode_label.startswith("수리") else "km"
    auto = rc.auto_cutoff(sales, ro)
    cut_text = st.text_input("관측 종료월", value="", placeholder=f"{rc.ym_label(auto)} (자동)")
    cutoff = fmt_ym_input(cut_text)
    if cut_text.strip() and cutoff is None:
        st.warning(f"형식이 올바르지 않아 자동값({rc.ym_label(auto)})을 씁니다. 예: 2026-11")
    cutoff = auto if cutoff is None else cutoff
    band, kpm = 2000.0, 1000.0
    if mode == "km":
        band = st.number_input("주행거리 구간 폭(km)", min_value=100.0, value=2000.0, step=100.0)
        kpm = st.number_input("월평균 주행거리(km/월)", min_value=10.0, value=1000.0, step=50.0,
                              help="아직 고장 나지 않은 차량의 주행거리 = 관측 개월 × 이 값(중도절단 가정)")
    st.subheader("검토 분류 필터")
    o1 = sorted(x for x in ro["c1"].unique())
    f1 = st.selectbox("대분류", ["전체"] + o1)
    sub = ro if f1 == "전체" else ro[ro["c1"] == f1]
    f2 = st.selectbox("중분류", ["전체"] + sorted(sub["c2"].unique()))
    sub = sub if f2 == "전체" else sub[sub["c2"] == f2]
    f3 = st.selectbox("소분류", ["전체"] + sorted(sub["c3"].unique()))
    st.subheader("예측 조건")
    if mode == "time":
        W = st.number_input("보증기간(개월)", min_value=1.0, value=12.0, step=1.0)
    else:
        W = st.number_input("보증 주행거리(km)", min_value=100.0, value=20000.0, step=1000.0)
    M = st.number_input("예측 기간(개월)", min_value=1.0, value=3.0, step=1.0)

ch = rc.build_chart(sales, ro, mode, cutoff, band, kpm, "" if f1 == "전체" else f1, "" if f2 == "전체" else f2, "" if f3 == "전체" else f3)
scale = band if mode == "km" else 1.0
unit = "km" if mode == "km" else "개월"

# ---- 요약
d = ch.drop
excl = []
for key, label in (("filtered", "분류 필터 제외"), ("no_sales", "판매량 표에 없는 판매월"), ("neg", "수리일이 판매일보다 빠름"),
                   ("after_cut", "관측 종료월 이후"), ("no_km", "주행거리 없음")):
    if d.get(key):
        excl.append(f"{label} {d[key]:,}")
if r_skip:
    excl.append(f"판매일·수리일 인식 불가 {r_skip:,}")
for n in notes:
    st.sidebar.caption(n)
st.success(f"분석 대상 RO {ch.used:,}건 · 판매 {len(ch.cohorts)}개월 · 관측 종료월 {rc.ym_label(ch.cutoff)}" + (f"  \n제외: {' · '.join(excl)}" if excl else ""))
for w in ch.warn[:5]:
    st.warning(w)
if len(ch.warn) > 5:
    st.warning(f"경고 {len(ch.warn) - 5}건 더 있음")
if ch.cohorts.empty:
    st.stop()

# ---- 2. 네바다 차트
st.header("② 네바다 차트")
st.caption("행 = 판매년월(둘째 열 = 판매대수), 열 = " + ("수리년월" if mode == "time" else "주행거리 구간") +
           ". 칸 = 그 판매월 차량의 수리 건수이며, 회색 칸은 " + ("판매 이전(해당 없음)" if mode == "time" else "가정 주행거리 밖 구간") + "입니다.")
nv = rc.nevada_frame(ch)
count_cols = [c for c in nv.columns if c not in ("판매대수", "누적고장", "중도절단", "불량률", "관측(개월)", "가정 주행거리(km)")]
st.dataframe(style_nevada(nv, len(ch.cohorts), count_cols), width="stretch", height=min(640, 38 * (len(nv) + 1)))
st.download_button("네바다 차트 CSV 받기", nv.to_csv(encoding="utf-8-sig").encode("utf-8-sig"), "nevada_chart.csv", "text/csv")

# ---- 3. 와이블 입력 데이터
st.header("③ 와이블 입력 데이터")
st.caption("같은 경과 시점끼리 합산합니다. 고장 = 해당 구간 발생 수, 중도절단 = 관측 종료 시점까지 고장 나지 않은 차량.")
wd = rc.weibull_input_frame(ch, scale)
c1, c2 = st.columns([1, 2])
c1.dataframe(wd, width="stretch", hide_index=True, height=min(420, 38 * (len(wd) + 1)))
c2.download_button("와이블 입력 데이터 CSV 받기 (Minitab·엑셀용)", wd.to_csv(index=False).encode("utf-8-sig"), "weibull_input.csv", "text/csv")

# ---- 4. 적합 결과
st.header("④ 와이블 적합 결과")
fit = rc.fit_weibull(ch.fail, ch.susp)
if "error" in fit:
    st.warning(fit["error"])
    st.stop()

mu = 1.0 * scale
Fw = rc.cdf(W / scale, fit["beta"], fit["eta"])
extra = rc.predict_extra(ch.cohorts, fit["beta"], fit["eta"], M if mode == "time" else M * kpm / band)
rem = float(ch.cohorts["rem"].sum())
wlab = f"{W:,.0f}{'개월' if mode == 'time' else 'km'}"
m = st.columns(3)
m[0].metric("형상모수 β", f"{fit['beta']:.2f}", ci_text(fit["beta_ci"]), delta_color="off")
m[1].metric(f"척도모수 η ({unit})", f"{g(fit['eta'] * scale)}", ci_text(fit["eta_ci"], scale), delta_color="off")
m[2].metric(f"B10 수명 ({unit})", f"{g(fit['b10'] * scale)}", ci_text(fit["b10_ci"], scale), delta_color="off")
m = st.columns(3)
m[0].metric(f"보증 {wlab} 누적불량률", pct(Fw))
m[1].metric(f"향후 {M:g}개월 추가 고장", f"{extra:,.0f}건", f"잔존 {rem:,.0f}대 대상", delta_color="off")
m[2].metric(f"평균수명 MTTF ({unit})", f"{g(fit['mttf'] * scale)}")
rr = fit["rr"]
st.dataframe(pd.DataFrame({"방법": ["MLE (주 결과)", "순위회귀 (참고)"], "β": [fit["beta"], rr["beta"]],
                           f"η ({unit})": [fit["eta"] * scale, rr["eta"] * scale], "R²": [None, rr["r2"]]}),
             hide_index=True, width="stretch")

# ---- 5. 확률지
st.header("⑤ 와이블 확률지")
st.plotly_chart(probability_plot(ch, fit, scale, "경과 시간 (개월, 로그)" if mode == "time" else "주행거리 (km, 로그)"), width="stretch")

# ---- 6. 해석·예측
st.header("⑥ 해석 · 예측")
b = fit["beta"]
if fit["beta_ci"]:
    if fit["beta_ci"][1] < 1:
        shape = "**초기고장형**(β<1): 시간(주행)이 지날수록 고장률이 감소합니다. 공정·부품 초기불량, 출하검사 강화를 먼저 점검하세요."
    elif fit["beta_ci"][0] > 1:
        shape = "**마모고장형**(β>1): 시간(주행)이 지날수록 고장률이 증가합니다. 열화·피로·마모 원인을 찾고 예방정비 주기를 검토하세요."
    else:
        shape = "**우발고장형에 가까움**: β의 95% 신뢰구간이 1을 포함해 고장률 증가/감소를 단정하기 어렵습니다."
else:
    shape = ("**초기고장형 경향**(β<1)" if b < 0.9 else "**마모고장형 경향**(β>1)" if b > 1.1 else "**우발고장형 경향**(β≈1)") + " (신뢰구간 계산 불가)"
st.markdown(f"- β = {b:.2f} → {shape}")
st.markdown(f"- B10 수명은 {g(fit['b10'] * scale)}{unit}입니다. 제품의 10%가 이 시점까지 고장 나는 것으로 추정됩니다.")
over = W / scale > ch.max_age
st.markdown(f"- 보증 {wlab} 시점 누적불량률은 약 {pct(Fw)}입니다." + (" **관측 범위를 넘는 외삽**이라 불확실성이 큽니다." if over else ""))
if math.isfinite(rr["beta"]) and abs(rr["beta"] - b) / b > 0.25:
    st.markdown("- MLE와 순위회귀의 β 차이가 큽니다. 점이 직선에서 벗어나면 고장모드가 섞였거나(검토 분류로 나눠 분석), 위치모수가 있는 3-모수 와이블을 검토하세요.")
if fit["total_f"] < 10:
    st.warning(f"고장 수가 {fit['total_f']:,}건으로 적어 추정 정밀도가 낮습니다(신뢰구간 참고).")
if fit["at_bound"]:
    st.warning("추정값이 탐색 한계에 닿았습니다. 입력 데이터와 분석 조건을 다시 확인하세요.")
if mode == "km":
    st.warning(f"주행거리 기준의 중도절단은 월평균 {kpm:,.0f}km/월 가정입니다. 이 값이 실제와 다르면 결과가 크게 달라질 수 있습니다.")
st.warning("RO 접수 지연이 있으면 최근 판매월의 고장이 과소 집계되어 불량률이 낮게 나옵니다.")
st.caption("방법: 구간(군집) 데이터에 대한 최우도법(2-모수 와이블), 점은 Johnson 보정 순위 + Benard 중앙순위, 신뢰구간은 로그 척도 Wald 95%. "
           "참고용 분석이며 중요한 판단은 전문 소프트웨어 결과와 교차 확인하세요.")
