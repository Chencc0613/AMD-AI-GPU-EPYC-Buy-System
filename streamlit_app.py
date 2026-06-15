
from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import amd_ai_gpu_epyc_buy_system as core

APP_BUILD_VERSION = "AMD_AI_GPU_EPYC_APP_V1_2026_06_15"

st.set_page_config(
    page_title="AMD AI GPU + EPYC Buy System",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.block-container { padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1380px; }
[data-testid="stSidebar"] { background: #0B0F17; }
.card {
    background: #111827;
    border: 1px solid #263244;
    border-radius: 18px;
    padding: 18px 20px;
    min-height: 118px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.18);
}
.card .label { color:#F9FAFB; font-weight: 800; font-size: 0.95rem; }
.card .value { color:#FFFFFF; font-size: 1.75rem; font-weight: 900; margin-top: 6px; }
.badge-green, .badge-red, .badge-yellow, .badge-gray {
    display:inline-block; padding:5px 10px; border-radius:999px; font-weight:800; margin-top:8px;
}
.badge-green { background:#14532D; color:#4ADE80; }
.badge-red { background:#5B1A1A; color:#F87171; }
.badge-yellow { background:#713F12; color:#FBBF24; }
.badge-gray { background:#1F2937; color:#CBD5E1; }
.big-action-buy {
    background: linear-gradient(135deg, #14532D, #166534);
    border: 1px solid #22C55E;
    border-radius: 22px;
    padding: 24px;
}
.big-action-hold {
    background: linear-gradient(135deg, #422006, #713F12);
    border: 1px solid #F59E0B;
    border-radius: 22px;
    padding: 24px;
}
.big-action-title { font-size: 2.4rem; font-weight: 950; color:white; }
.big-action-sub { color:#F9FAFB; font-size:1.05rem; margin-top: 6px; }
.driver-note { color:#CBD5E1; font-size:0.92rem; line-height:1.45; }
hr { border-color:#263244; }
.stTabs [data-baseweb="tab-list"] { gap: 16px; }
.stTabs [data-baseweb="tab"] { font-weight: 850; }
@media (max-width: 760px) {
    .card { min-height: 96px; padding: 14px 15px; }
    .card .value { font-size: 1.45rem; }
    .big-action-title { font-size: 1.85rem; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def is_nan(x: Any) -> bool:
    try:
        return bool(pd.isna(x))
    except Exception:
        return False


def safe_json_obj(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, bool)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return safe_json_obj(obj.item())
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    if isinstance(obj, pd.DataFrame):
        df = obj.copy().reset_index()
        for c in df.columns:
            df[c] = df[c].map(safe_json_obj)
        return df.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        s = obj.copy()
        s.index = s.index.map(lambda x: x.isoformat() if hasattr(x, "isoformat") else str(x))
        return {str(k): safe_json_obj(v) for k, v in s.to_dict().items()}
    if isinstance(obj, dict):
        return {str(k): safe_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [safe_json_obj(x) for x in obj]
    if hasattr(obj, "isoformat"):
        try:
            return obj.isoformat()
        except Exception:
            pass
    try:
        if is_nan(obj):
            return None
    except Exception:
        pass
    return str(obj)


def safe_json_dumps(obj: Any) -> str:
    try:
        return json.dumps(safe_json_obj(obj), ensure_ascii=False, indent=2)
    except Exception as e:
        fallback = {"json_export_error": str(e), "message": "Object could not be fully serialized."}
        return json.dumps(fallback, ensure_ascii=False, indent=2)


def fmt_money(x: Any, digits: int = 2) -> str:
    x = core._safe_float(x)
    if pd.isna(x):
        return "NA"
    return f"${x:,.{digits}f}"


def fmt_num(x: Any, digits: int = 2) -> str:
    x = core._safe_float(x)
    if pd.isna(x):
        return "NA"
    return f"{x:,.{digits}f}"


def fmt_pct(x: Any, digits: int = 2) -> str:
    x = core._safe_float(x)
    if pd.isna(x):
        return "NA"
    return f"{x * 100:.{digits}f}%"


def metric_card(label: str, value: str, sub: str = "", tone: str = "green") -> None:
    cls = {"green":"badge-green", "red":"badge-red", "yellow":"badge-yellow", "gray":"badge-gray"}.get(tone, "badge-gray")
    st.markdown(f"""
    <div class="card">
      <div class="label">{label}</div>
      <div class="value">{value}</div>
      <span class="{cls}">{sub}</span>
    </div>
    """, unsafe_allow_html=True)


st.sidebar.title("🧩 AMD AI GPU / EPYC")
st.sidebar.caption(f"Build: {APP_BUILD_VERSION}")

with st.sidebar.expander("帳戶 / 持股", expanded=True):
    equity_usd = st.number_input("Equity USD", min_value=0.0, value=float(core.EQUITY_USD), step=100.0)
    free_cash_usd = st.number_input("Free Cash USD", min_value=0.0, value=float(core.FREE_CASH_USD), step=50.0)
    shares = st.number_input("AMD Shares", min_value=0.0, value=float(core.AMD_SHARES), step=1.0)
    avg_cost = st.number_input("AMD Avg Cost", min_value=0.0, value=float(core.AMD_AVG_COST), step=1.0)
    haircut = st.slider("Cash haircut", 0.0, 1.0, float(core.HAIRCUT), 0.05)

with st.sidebar.expander("AI GPU / Data Center 財報輸入", expanded=True):
    st.caption("這裡填財報後的硬數字。AMD 不能只看 AI 口號，要看 MI GPU 是否變成實際 Data Center revenue。")
    ai_gpu_growth = st.number_input("AI GPU Revenue Growth YoY %", value=0.0, step=5.0) / 100.0
    ai_gpu_mix = st.number_input("AI GPU Revenue Mix %", value=0.0, step=1.0) / 100.0
    dc_growth = st.number_input("Data Center Revenue Growth YoY %", value=0.0, step=5.0) / 100.0
    dc_guide_surprise = st.number_input("Data Center Guidance Surprise %", value=0.0, step=1.0) / 100.0
    use_financial_inputs = st.checkbox("啟用 AI GPU / Data Center 數字輸入", value=False)

with st.sidebar.expander("AMD Driver 分數", expanded=True):
    st.caption("+1 = 順風；0 = 中性/沒資料；-1 = 逆風。AMD 最重要的是 adoption / ROCm / EPYC / margin，不是單純 PE。")
    mi_adoption = st.slider("MI Series Adoption", -1.0, 1.0, 0.0, 0.05, help="MI300/MI325/MI350/MI400 ramp、客戶上修、rack scale 進展")
    customer_breadth = st.slider("Cloud Customer Breadth", -1.0, 1.0, 0.0, 0.05, help="客戶是否從單一大客戶變成多家 hyperscaler 採用")
    customer_qual = st.slider("Customer Qualification", -1.0, 1.0, 0.0, 0.05, help="GPU/系統 qualification 是否擴張")
    rocm_gap = st.slider("ROCm vs CUDA Gap", -1.0, 1.0, 0.0, 0.05, help="+1 = ROCm gap 縮小；-1 = 軟體差距擴大")
    sw_ecosystem = st.slider("Software Ecosystem", -1.0, 1.0, 0.0, 0.05, help="PyTorch、enterprise tooling、inference stack、developer adoption")
    epyc_cpu = st.slider("EPYC Server CPU", -1.0, 1.0, 0.0, 0.05, help="EPYC share gain / ASP / Turin 下一代進展")
    client_pc = st.slider("Client PC Recovery", -1.0, 1.0, 0.0, 0.05)
    gaming_drag = st.slider("Gaming / Semi-custom Drag", -1.0, 1.0, 0.0, 0.05, help="+1 = 拖累減輕；-1 = console/gaming decline 惡化")
    gm_improve = st.slider("Gross Margin Improvement", -1.0, 1.0, 0.0, 0.05, help="+1 = AI GPU ramp 不壓毛利且產品 mix 改善")
    supply_exec = st.slider("Supply Chain / Execution", -1.0, 1.0, 0.0, 0.05, help="HBM/CoWoS/系統供應與執行力")
    competition = st.slider("Competition Pressure", -1.0, 1.0, 0.0, 0.05, help="+1 = 競爭壓力緩解；-1 = NVDA / AVGO / custom ASIC 壓力升高")
    china_risk = st.slider("China / Export Risk", -1.0, 1.0, 0.0, 0.05, help="+1 = 風險緩解；-1 = 風險升高")

with st.sidebar.expander("估值 / 財務資料覆蓋", expanded=False):
    st.caption("yfinance 抓不到或你想用 Non-GAAP / normalized 數字時再填。留 0 代表不用覆蓋。")
    forward_pe_ov = st.number_input("Forward PE override", min_value=0.0, value=0.0, step=0.5)
    trailing_pe_ov = st.number_input("Trailing PE override", min_value=0.0, value=0.0, step=0.5)
    forward_eps_ov = st.number_input("Forward EPS override", min_value=0.0, value=0.0, step=0.1)
    trailing_eps_ov = st.number_input("Trailing EPS override", min_value=0.0, value=0.0, step=0.1)
    gross_margin_ov = st.number_input("Gross margin override %", min_value=0.0, value=0.0, step=1.0) / 100.0
    operating_margin_ov = st.number_input("Operating margin override %", min_value=0.0, value=0.0, step=1.0) / 100.0
    fcf_margin_ov = st.number_input("FCF margin override %", min_value=0.0, value=0.0, step=1.0) / 100.0

with st.sidebar.expander("系統規則", expanded=False):
    trend_mode = st.selectbox("Trend mode", ["BALANCED", "LOOSE", "STRICT"], index=0)
    allow_below_ma200 = st.checkbox("允許低於 MA200 仍小買", value=True)
    pe_source = st.selectbox("PE source", ["FORWARD", "BLENDED", "CONSERVATIVE", "TRAILING"], index=0)
    manual_growth = st.slider("Manual EPS growth fallback %", 5.0, 70.0, float(core.RISK_RULES["MANUAL_EPS_GROWTH"] * 100), 1.0) / 100.0

manual = dict(core.AMD_MANUAL)
manual.update({
    "MI_SERIES_ADOPTION_SCORE": mi_adoption,
    "CLOUD_CUSTOMER_BREADTH_SCORE": customer_breadth,
    "CUSTOMER_QUALIFICATION_SCORE": customer_qual,
    "ROCM_CUDA_GAP_SCORE": rocm_gap,
    "SOFTWARE_ECOSYSTEM_SCORE": sw_ecosystem,
    "EPYC_SERVER_CPU_SCORE": epyc_cpu,
    "CLIENT_PC_RECOVERY_SCORE": client_pc,
    "GAMING_SEMICUSTOM_DRAG_SCORE": gaming_drag,
    "GROSS_MARGIN_IMPROVEMENT_SCORE": gm_improve,
    "SUPPLY_CHAIN_EXECUTION_SCORE": supply_exec,
    "COMPETITION_PRESSURE_SCORE": competition,
    "CHINA_EXPORT_RISK_SCORE": china_risk,
})
if use_financial_inputs:
    manual.update({
        "AI_GPU_REVENUE_GROWTH_YOY": ai_gpu_growth,
        "AI_GPU_REVENUE_MIX": ai_gpu_mix,
        "DATA_CENTER_REVENUE_GROWTH_YOY": dc_growth,
        "DATA_CENTER_GUIDANCE_SURPRISE": dc_guide_surprise,
    })

rules = {
    "BUY_TREND_MODE": trend_mode,
    "NO_BUY_BELOW_MA200": not allow_below_ma200,
    "PE_SOURCE": pe_source,
    "MANUAL_EPS_GROWTH": manual_growth,
}

overrides = {}
for k, v in {
    "forward_pe": forward_pe_ov,
    "trailing_pe": trailing_pe_ov,
    "forward_eps": forward_eps_ov,
    "trailing_eps": trailing_eps_ov,
    "gross_margin": gross_margin_ov,
    "operating_margin": operating_margin_ov,
    "fcf_margin": fcf_margin_ov,
}.items():
    if v and v > 0:
        overrides[k] = v

config = {
    "equity_usd": equity_usd,
    "free_cash_usd": free_cash_usd,
    "shares": shares,
    "avg_cost": avg_cost,
    "haircut": haircut,
    "manual": manual,
    "rules": rules,
    "overrides": overrides,
}

st.title("🧩 AMD AI GPU + EPYC Buy System")
st.caption("AMD 專用：MI-series AI GPU adoption、ROCm/CUDA gap、EPYC server CPU、hyperscaler breadth、margin/FCF、client/gaming drag。手動執行，非自動下單。")

try:
    result = core.run_system(config)
except Exception as e:
    st.error(f"系統執行失敗：{e}")
    st.stop()

stock = result["stock_risk"]
pe_pack = result["pe_pack"]
peg_pack = result["peg_pack"]
driver_pack = result["driver_pack"]
macro = result["macro"]
fund = result["fundamentals"]
components = result["components"]

act_cls = "big-action-buy" if result["action"] == "BUY" else "big-action-hold"
sub = f"Est Buy {fmt_money(result['est_buy_usd'], 0)} ｜ Shares {fmt_num(result['buy_shares'], 0)} ｜ Price {fmt_money(result['last_price'])}"
st.markdown(f"""
<div class="{act_cls}">
  <div class="big-action-title">{result['action']} AMD</div>
  <div class="big-action-sub">{sub}</div>
</div>
""", unsafe_allow_html=True)

st.write("")
c1, c2, c3, c4 = st.columns(4)
with c1:
    tone = "green" if stock.get("dd_120", 0) > -0.15 else "yellow"
    metric_card("AMD Price", fmt_money(result["last_price"]), f"DD120 {fmt_pct(stock.get('dd_120'))}", tone)
with c2:
    metric_card("Est Buy", fmt_money(result["est_buy_usd"], 0), f"Cash left {fmt_money(free_cash_usd - result['est_buy_usd'], 0)}", "green" if result["action"] == "BUY" else "gray")
with c3:
    metric_card("Driver Score", fmt_num(driver_pack["total_score"]), driver_pack["driver_state"], "green" if driver_pack["total_score"] >= 0 else "yellow")
with c4:
    metric_card("Valuation Scale", fmt_num(result["valuation_scale"]), f"PE {pe_pack.get('pe_state')} / PEG {peg_pack.get('peg_state')}", "green" if result["valuation_scale"] >= 0.7 else "yellow")

c5, c6, c7, c8 = st.columns(4)
with c5:
    metric_card("Forward PE", fmt_num(pe_pack.get("forward_pe")), f"Selected {fmt_num(pe_pack.get('selected_pe'))}", "green")
with c6:
    metric_card("AI PEG", fmt_num(peg_pack.get("peg")), f"Growth {fmt_pct(peg_pack.get('used_growth_rate'))}", "green" if peg_pack.get("peg_scale", 1) >= 0.7 else "yellow")
with c7:
    metric_card("Margin / FCF", fmt_pct(fund.get("gross_margin")), f"FCF {fmt_pct(fund.get('fcf_margin'))}", "green")
with c8:
    metric_card("Macro", macro.get("regime", "NA"), f"Risk {core.pretty(macro.get('latest', {}).get('TotalScore', np.nan))}", "green" if macro.get("regime") not in ["CRISIS", "RISK-OFF"] else "red")

tabs = st.tabs(["決策", "驅動因子", "估值", "風險 / 宏觀", "AMD Inputs", "資料"])

with tabs[0]:
    left, right = st.columns([1.15, 1.0])
    with left:
        st.subheader("Price / Trend")
        df = stock["df"].copy()
        df["MA50"] = df["Close"].rolling(50).mean()
        df["MA200"] = df["Close"].rolling(200).mean()
        plot_df = df.tail(520).reset_index()
        xcol = "Date" if "Date" in plot_df.columns else plot_df.columns[0]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=plot_df[xcol], y=plot_df["Close"], name="AMD"))
        fig.add_trace(go.Scatter(x=plot_df[xcol], y=plot_df["MA50"], name="MA50"))
        fig.add_trace(go.Scatter(x=plot_df[xcol], y=plot_df["MA200"], name="MA200"))
        fig.update_layout(height=430, margin=dict(l=10,r=10,t=10,b=10), template="plotly_dark", legend=dict(orientation="v"))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Buy Scale Components")
        fig2 = px.bar(components, x="component", y="scale", text="scale", template="plotly_dark")
        fig2.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        fig2.update_layout(height=430, margin=dict(l=10,r=10,t=10,b=10), yaxis_range=[0, max(1.25, float(components["scale"].max()) + 0.15)])
        st.plotly_chart(fig2, use_container_width=True)
        st.subheader("決策原因")
        st.json(result.get("reasons", []))

with tabs[1]:
    st.subheader("AMD Driver Score")
    score_df = driver_pack["score_df"].copy()
    fig = px.bar(score_df, x="driver", y="score", text="score", template="plotly_dark")
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(height=460, margin=dict(l=10,r=10,t=10,b=10), yaxis_range=[-1.1, 1.1])
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(score_df, use_container_width=True)
    st.markdown("### Driver Notes")
    for _, note in driver_pack.get("notes", {}).items():
        st.markdown(f"<div class='driver-note'>• {note}</div>", unsafe_allow_html=True)

with tabs[2]:
    st.subheader("Valuation / PEG")
    a, b, c = st.columns(3)
    with a:
        metric_card("Selected PE", fmt_num(pe_pack.get("selected_pe")), pe_pack.get("pe_state", "NA"), "green" if pe_pack.get("pe_scale", 1) >= 0.7 else "yellow")
    with b:
        metric_card("PEG", fmt_num(peg_pack.get("peg")), peg_pack.get("peg_state", "NA"), "green" if peg_pack.get("peg_scale", 1) >= 0.7 else "yellow")
    with c:
        metric_card("Used Growth", fmt_pct(peg_pack.get("used_growth_rate")), peg_pack.get("growth_quality", "NA"), "green")
    st.markdown("### PE Pack")
    st.json(safe_json_obj(pe_pack))
    st.markdown("### PEG Pack")
    st.json(safe_json_obj(peg_pack))

with tabs[3]:
    st.subheader("Macro / Risk")
    mdf = macro.get("factors", pd.DataFrame())
    if isinstance(mdf, pd.DataFrame) and not mdf.empty:
        plot = mdf[["Liquidity", "Credit", "Volatility", "Growth", "Rate", "Geo", "TotalScore"]].tail(260).reset_index()
        xcol = "index" if "index" in plot.columns else plot.columns[0]
        fig = go.Figure()
        for col in ["Liquidity", "Credit", "Volatility", "Growth", "Rate", "Geo", "TotalScore"]:
            fig.add_trace(go.Scatter(x=plot[xcol], y=plot[col], name=col))
        fig.update_layout(height=470, template="plotly_dark", margin=dict(l=10,r=10,t=10,b=10))
        st.plotly_chart(fig, use_container_width=True)
    st.json(safe_json_obj({"regime": macro.get("regime"), "crisis_on": macro.get("crisis_on"), "latest": macro.get("latest"), "flags": macro.get("crisis_flags")}))

with tabs[4]:
    st.subheader("Manual Inputs")
    st.dataframe(pd.DataFrame([manual]).T.rename(columns={0:"value"}), use_container_width=True)
    st.markdown("### AMD 檢查重點")
    st.markdown("""
    - **AI GPU revenue growth**：MI300/MI325/MI350/MI400 是否真的轉成營收，而不是只有口號。  
    - **ROCm / CUDA gap**：AMD 最大折價來源之一；gap 縮小才有估值擴張。  
    - **Customer breadth**：如果只靠少數客戶，估值品質較差；多 hyperscaler 採用才更強。  
    - **EPYC server CPU**：這是 AMD Data Center 的穩定底盤，能抵消 GPU 波動。  
    - **Gross margin**：AI GPU ramp 如果壓低毛利，股價會被重新定價。  
    - **Competition pressure**：NVDA、AVGO ASIC、雲端自研晶片都是 AMD 的真實壓力。  
    """)

with tabs[5]:
    st.subheader("Export")
    clean_result = safe_json_obj(result)
    st.download_button("下載 JSON", data=safe_json_dumps(clean_result), file_name="amd_buy_system_result.json", mime="application/json")
    st.download_button("下載 Components CSV", data=components.to_csv(index=False), file_name="amd_components.csv", mime="text/csv")
    st.markdown("### Raw Result Preview")
    st.json({"action": result["action"], "price": result["last_price"], "est_buy_usd": result["est_buy_usd"], "driver_score": driver_pack["total_score"], "valuation_scale": result["valuation_scale"]})
