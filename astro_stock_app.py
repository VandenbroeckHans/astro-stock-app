"""
Astro-Stock Analyse — grafische applicatie (Streamlit)
========================================================

Draai lokaal met:

    py -3.11 -m pip install -r requirements.txt
    py -3.11 -m streamlit run astro_stock_app.py

4 tabbladen:
  1. Mercurius-in-teken   — Mercurius-transits vs koersrendement
  2. Jupiter-sector       — Jupiter-transits vs sector-mandje
  3. Jupiter-Pluto        — 100-baggers vs controlegroep (first-trade-chart)
  4. Wyckoff / Volumeprofiel — candlestick + volumeprofiel + RSI, als hulp
     om zelf Wyckoff-achtige steun/weerstandszones te herkennen. Dit
     detecteert GEEN fases automatisch (dat vereist mensinterpretatie) —
     het visualiseert alleen waar het meeste volume verhandeld is (Point of
     Control, Value Area), wat de basisbouwstenen zijn die Wyckoff-analisten
     gebruiken.

Blijft een instrument om hypotheses kritisch te toetsen, geen bevestiging,
en geen financieel advies.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    import swisseph as swe
except Exception as e:
    st.error(f"pyswisseph kon niet geladen worden. Technische foutmelding:\n\n`{type(e).__name__}: {e}`")
    st.stop()

try:
    import yfinance as yf
except Exception as e:
    st.error(f"yfinance kon niet geladen worden. Technische foutmelding:\n\n`{type(e).__name__}: {e}`")
    st.stop()

from scipy import stats


# ===========================================================================
# VISUELE STIJL — donker/"futuristisch" thema
# ===========================================================================

ACCENT_CYAN = "#00E5FF"
ACCENT_PURPLE = "#B967FF"
ACCENT_MAGENTA = "#FF3D8A"
ACCENT_GREEN = "#39FF9D"
BG_DARK = "#0B0E17"
BG_CARD = "rgba(255,255,255,0.035)"

st.set_page_config(page_title="Astro-Stock Analyse", page_icon="\U0001F4C8", layout="wide")

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Space+Grotesk:wght@400;500;600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Space Grotesk', sans-serif;
    }}

    .stApp {{
        background: radial-gradient(circle at 15% 0%, #131a2b 0%, {BG_DARK} 45%, #05070c 100%);
        color: #E8ECFB;
    }}

    h1, h2, h3 {{
        font-family: 'Orbitron', sans-serif !important;
        letter-spacing: 0.5px;
    }}

    h1 {{
        background: linear-gradient(90deg, {ACCENT_CYAN}, {ACCENT_PURPLE} 55%, {ACCENT_MAGENTA});
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 0 30px rgba(0,229,255,0.25);
    }}

    [data-testid="stMetric"] {{
        background: {BG_CARD};
        border: 1px solid rgba(0,229,255,0.25);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 0 18px rgba(0,229,255,0.08), inset 0 0 25px rgba(185,103,255,0.04);
    }}
    [data-testid="stMetricValue"] {{
        color: {ACCENT_CYAN} !important;
        font-family: 'Orbitron', sans-serif;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: {BG_CARD};
        border-radius: 10px 10px 0 0;
        border: 1px solid rgba(255,255,255,0.06);
        padding: 10px 16px;
        color: #9AA5C0;
    }}
    .stTabs [aria-selected="true"] {{
        color: {ACCENT_CYAN} !important;
        border-bottom: 2px solid {ACCENT_CYAN} !important;
        text-shadow: 0 0 12px rgba(0,229,255,0.5);
    }}

    .stButton > button {{
        background: linear-gradient(90deg, {ACCENT_CYAN}, {ACCENT_PURPLE});
        color: #05070c;
        font-weight: 700;
        border: none;
        border-radius: 10px;
        padding: 0.6em 1.4em;
        box-shadow: 0 0 20px rgba(0,229,255,0.35);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }}
    .stButton > button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 0 28px rgba(185,103,255,0.55);
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        overflow: hidden;
    }}

    hr {{
        border-color: rgba(255,255,255,0.08);
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def dark_layout(fig: go.Figure, title: str, height: int = 460) -> go.Figure:
    """Past het donkere/neon thema toe op een plotly-figuur."""
    fig.update_layout(
        title=dict(text=title, font=dict(family="Orbitron, sans-serif", size=16, color="#E8ECFB")),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        font=dict(family="Space Grotesk, sans-serif", color="#C7CEE8"),
        height=height,
        margin=dict(l=40, r=30, t=60, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.08)")
    return fig


# ===========================================================================
# EPHEMERIS KERNLOGICA
# ===========================================================================

SIGNS = [
    "Ram", "Stier", "Tweelingen", "Kreeft", "Leeuw", "Maagd",
    "Weegschaal", "Schorpioen", "Boogschutter", "Steenbok", "Waterman", "Vissen",
]

PLANETS = {
    "Zon": swe.SUN, "Maan": swe.MOON, "Mercurius": swe.MERCURY,
    "Venus": swe.VENUS, "Mars": swe.MARS, "Jupiter": swe.JUPITER,
    "Saturnus": swe.SATURN, "Uranus": swe.URANUS, "Neptunus": swe.NEPTUNE,
    "Pluto": swe.PLUTO,
}

ASPECTS = {"conjunctie": 0.0, "sextiel": 60.0, "vierkant": 90.0, "driehoek": 120.0, "oppositie": 180.0}


def julian_day_ut(dt: datetime) -> float:
    return swe.julday(dt.year, dt.month, dt.day, dt.hour + dt.minute / 60.0)


def planet_longitude(jd_ut: float, planet_code: int) -> float:
    pos, _ = swe.calc_ut(jd_ut, planet_code)
    return pos[0] % 360.0


def longitude_to_sign(longitude: float) -> str:
    return SIGNS[int(longitude // 30) % 12]


def angular_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def aspect_between(long_a: float, long_b: float, orb: float) -> Optional[str]:
    diff = angular_diff(long_a, long_b)
    for naam, hoek in ASPECTS.items():
        if abs(diff - hoek) <= orb:
            return naam
    return None


@st.cache_data(show_spinner=False)
def planeet_teken_reeks(planeet: str, start: str, eind: str) -> pd.Series:
    dates = pd.date_range(start=start, end=eind, freq="D")
    code = PLANETS[planeet]
    tekens = [longitude_to_sign(planet_longitude(julian_day_ut(datetime(d.year, d.month, d.day, 12, 0)), code)) for d in dates]
    return pd.Series(tekens, index=dates, name=f"{planeet}_teken")


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


@st.cache_data(show_spinner=False)
def koersdata(ticker: str, start: str, eind: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=eind, progress=False, auto_adjust=True)
    df = _flatten_columns(df)
    if df.empty:
        return df
    df["rendement"] = df["Close"].pct_change()
    return df.dropna(subset=["rendement"])


@st.cache_data(show_spinner=False)
def ohlcv_data(ticker: str, start: str, eind: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=eind, progress=False, auto_adjust=True)
    return _flatten_columns(df)


def test_teken_vs_rendement(koers: pd.DataFrame, tekens_reeks: pd.Series, tekens_van_interesse: list[str]) -> dict:
    tekens_aligned = tekens_reeks.reindex(koers.index, method="ffill")
    in_mask = tekens_aligned.isin(tekens_van_interesse)
    r_in = koers.loc[in_mask, "rendement"]
    r_buiten = koers.loc[~in_mask, "rendement"]
    if len(r_in) < 5 or len(r_buiten) < 5:
        return {"fout": "te weinig datapunten", "n_in": len(r_in), "n_buiten": len(r_buiten)}
    t_stat, p = stats.ttest_ind(r_in, r_buiten, equal_var=False)
    return {
        "n_in": int(len(r_in)), "n_buiten": int(len(r_buiten)),
        "gem_in_pct": float(r_in.mean()) * 100, "gem_buiten_pct": float(r_buiten.mean()) * 100,
        "t_stat": float(t_stat), "p_waarde": float(p),
    }


@st.cache_data(show_spinner=False)
def first_trade_posities(first_trade_date: str, tijd: str, lat: float, lon: float, utc_offset: float) -> dict:
    uur, minuut = map(int, tijd.split(":"))
    lokale_dt = datetime.strptime(first_trade_date, "%Y-%m-%d").replace(hour=uur, minute=minuut)
    utc_dt = lokale_dt - timedelta(hours=utc_offset)
    jd = julian_day_ut(utc_dt)
    _, ascmc = swe.houses(jd, lat, lon, b"P")
    posities = {naam: planet_longitude(jd, code) for naam, code in PLANETS.items()}
    posities["Ascendant"] = ascmc[0]
    return posities


# ===========================================================================
# WYCKOFF / VOLUMEPROFIEL HULPFUNCTIES
# ===========================================================================

def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def compute_volume_profile(df: pd.DataFrame, bins: int = 28) -> dict:
    price_min, price_max = float(df["Low"].min()), float(df["High"].max())
    edges = np.linspace(price_min, price_max, bins + 1)
    volume_per_bin = np.zeros(bins)

    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    idx = np.clip(np.digitize(typical.values, edges) - 1, 0, bins - 1)
    for i, v in zip(idx, df["Volume"].values):
        volume_per_bin[i] += v

    centers = (edges[:-1] + edges[1:]) / 2
    poc_idx = int(np.argmax(volume_per_bin))
    poc_price = centers[poc_idx]

    order = np.argsort(volume_per_bin)[::-1]
    total_volume = volume_per_bin.sum()
    cum = 0.0
    included = []
    for i in order:
        cum += volume_per_bin[i]
        included.append(i)
        if total_volume > 0 and cum / total_volume >= 0.70:
            break
    va_high = centers[max(included)]
    va_low = centers[min(included)]

    return {
        "centers": centers, "volumes": volume_per_bin,
        "poc": poc_price, "va_high": va_high, "va_low": va_low,
    }


# ===========================================================================
# UI HEADER
# ===========================================================================

st.title("\u2699\uFE0F ASTRO-STOCK ANALYSE")
st.caption(
    "Een instrument om astrologische, fundamentele en technische hypotheses over aandelenkoersen "
    "kritisch en statistisch te toetsen — geen financieel advies, geen bevestiging op voorhand."
)

tab1, tab2, tab3, tab4 = st.tabs([
    "\U0001FA90 Mercurius-in-teken",
    "\u2648 Jupiter-sector",
    "\U0001FA90\u2194\U0001F30C Jupiter-Pluto",
    "\U0001F4CA Wyckoff / Volumeprofiel",
])

# ---------------------------------------------------------------------------
# TAB 1 — Mercurius-in-teken
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("Presteert een aandeel anders als Mercurius in bepaalde tekens staat?")

    col1, col2, col3 = st.columns(3)
    with col1:
        ticker1 = st.text_input("Ticker", value="UCTT", key="t1_ticker")
    with col2:
        start1 = st.date_input("Startdatum", value=datetime(2004, 3, 1), key="t1_start")
    with col3:
        eind1 = st.date_input("Einddatum", value=datetime.today(), key="t1_eind")

    tekens_gekozen = st.multiselect("Tekens van interesse", SIGNS, default=["Tweelingen", "Maagd"], key="t1_tekens")
    test_alle = st.checkbox("Test ook alle 12 tekens apart (met Bonferroni-correctie)", value=True, key="t1_alle")

    if st.button("Analyseer", key="t1_run", type="primary"):
        with st.spinner("Koersdata en Mercurius-posities ophalen..."):
            koers = koersdata(ticker1, str(start1), str(eind1))
            if koers.empty:
                st.error(f"Geen koersdata gevonden voor {ticker1}.")
            else:
                merc_reeks = planeet_teken_reeks("Mercurius", str(start1), str(eind1))
                resultaat = test_teken_vs_rendement(koers, merc_reeks, tekens_gekozen)

                if "fout" in resultaat:
                    st.warning(f"Te weinig data: {resultaat}")
                else:
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Gem. rendement IN periode", f"{resultaat['gem_in_pct']:+.3f}%")
                    c2.metric("Gem. rendement BUITEN periode", f"{resultaat['gem_buiten_pct']:+.3f}%")
                    c3.metric("p-waarde", f"{resultaat['p_waarde']:.4f}")
                    c4.metric("Dagen in periode", resultaat["n_in"])

                    if resultaat["p_waarde"] < 0.05:
                        st.success("p < 0.05 — statistisch opvallend voor DEZE ene combinatie (zie hieronder voor de gecorrigeerde 12-tekens-test).")
                    else:
                        st.info("p ≥ 0.05 — niet te onderscheiden van toeval voor deze combinatie.")

                if test_alle:
                    st.markdown("---")
                    st.markdown("**Alle 12 tekens apart (Bonferroni-gecorrigeerd)**")
                    rows = []
                    for teken in SIGNS:
                        r = test_teken_vs_rendement(koers, merc_reeks, [teken])
                        if "fout" not in r:
                            rows.append({
                                "Teken": teken, "n dagen": r["n_in"],
                                "Gem. rendement %": round(r["gem_in_pct"], 4),
                                "p-waarde": round(r["p_waarde"], 4),
                                "p (Bonferroni)": round(min(r["p_waarde"] * 12, 1.0), 4),
                            })
                    df_alle = pd.DataFrame(rows).sort_values("p (Bonferroni)")
                    fig = go.Figure(go.Bar(
                        x=df_alle["Teken"], y=df_alle["Gem. rendement %"],
                        marker=dict(
                            color=[ACCENT_GREEN if p < 0.05 else "#4A5578" for p in df_alle["p (Bonferroni)"]],
                            line=dict(color="rgba(255,255,255,0.15)", width=1),
                        ),
                        text=df_alle["p (Bonferroni)"].apply(lambda p: f"p={p:.3f}"),
                    ))
                    dark_layout(fig, "Gemiddeld dagrendement per Mercurius-teken (groen = Bonferroni-significant)")
                    st.plotly_chart(fig, use_container_width=True)
                    st.dataframe(df_alle, use_container_width=True, hide_index=True)
                    if (df_alle["p (Bonferroni)"] < 0.05).sum() == 0:
                        st.caption("Geen enkel teken haalt Bonferroni-significantie — geen houdbaar bewijs voor een Mercurius-teken-effect bij dit aandeel.")

# ---------------------------------------------------------------------------
# TAB 2 — Jupiter-sector
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Presteert een sector-mandje beter als Jupiter door het gelinkte teken loopt?")

    col1, col2, col3 = st.columns(3)
    with col1:
        mandje_str = st.text_input("Tickers (komma-gescheiden)", value="JNJ, PFE, MRK, LLY, ABBV", key="t2_mandje")
    with col2:
        sector_teken = st.selectbox("Sector-teken", SIGNS, index=SIGNS.index("Vissen"), key="t2_teken")
    with col3:
        start2 = st.date_input("Startdatum", value=datetime(2000, 1, 1), key="t2_start")
    eind2 = st.date_input("Einddatum", value=datetime.today(), key="t2_eind")

    if st.button("Analyseer", key="t2_run", type="primary"):
        tickers = [t.strip().upper() for t in mandje_str.split(",") if t.strip()]
        with st.spinner("Koersdata en Jupiter-posities ophalen..."):
            jup_reeks = planeet_teken_reeks("Jupiter", str(start2), str(eind2))
            in_sector_mask = jup_reeks == sector_teken

            per_ticker_rows = []
            alle_in, alle_buiten = [], []
            for ticker in tickers:
                koers = koersdata(ticker, str(start2), str(eind2))
                if koers.empty:
                    per_ticker_rows.append({"Ticker": ticker, "Status": "geen data"})
                    continue
                mask = in_sector_mask.reindex(koers.index, method="ffill")
                r_in = koers.loc[mask, "rendement"]
                r_buiten = koers.loc[~mask, "rendement"]
                alle_in.append(r_in)
                alle_buiten.append(r_buiten)
                per_ticker_rows.append({
                    "Ticker": ticker, "Status": "ok",
                    "Gem. in sector %": round(float(r_in.mean()) * 100, 4),
                    "Gem. buiten sector %": round(float(r_buiten.mean()) * 100, 4),
                    "n in sector": len(r_in),
                })

            st.dataframe(pd.DataFrame(per_ticker_rows), use_container_width=True, hide_index=True)

            if alle_in:
                r_in_tot = pd.concat(alle_in)
                r_buiten_tot = pd.concat(alle_buiten)
                t_stat, p = stats.ttest_ind(r_in_tot, r_buiten_tot, equal_var=False)

                c1, c2, c3 = st.columns(3)
                c1.metric("Gem. rendement in sector-periode", f"{r_in_tot.mean()*100:+.3f}%")
                c2.metric("Gem. rendement buiten", f"{r_buiten_tot.mean()*100:+.3f}%")
                c3.metric("p-waarde (mandje totaal)", f"{p:.4f}")

                fig = go.Figure(go.Bar(
                    x=["In sector-periode", "Buiten sector-periode"],
                    y=[r_in_tot.mean() * 100, r_buiten_tot.mean() * 100],
                    marker_color=[ACCENT_GREEN if p < 0.05 else "#4A5578"] * 2,
                ))
                dark_layout(fig, f"Mandje-rendement — Jupiter in {sector_teken}", height=380)
                st.plotly_chart(fig, use_container_width=True)

                if p < 0.05:
                    st.success("p < 0.05 — let op: dit is 1 sector/teken-combinatie. Bij meerdere combinaties uitproberen, corrigeer je hier ook voor multiple comparisons.")
                else:
                    st.info("p ≥ 0.05 — niet te onderscheiden van toeval.")

# ---------------------------------------------------------------------------
# TAB 3 — Jupiter-Pluto aspect: Magnificent 7 vs controlegroep
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Hebben '100-baggers' vaker een Jupiter-Pluto aspect in hun first-trade-chart?")
    st.caption("De belangrijkste test: als beide groepen ongeveer hetzelfde percentage laten zien, is de claim waardeloos — Jupiter-Pluto aspecten komen sowieso vaak voor.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        orb = st.slider("Orb (graden)", 1.0, 10.0, 6.0, 0.5, key="t3_orb")
    with col2:
        beurs_lat = st.number_input("Beurs breedtegraad", value=40.7128, format="%.4f", key="t3_lat")
    with col3:
        beurs_lon = st.number_input("Beurs lengtegraad", value=-74.0060, format="%.4f", key="t3_lon")
    with col4:
        utc_offset = st.number_input("UTC-offset beurs (bv. EST = -5)", value=-5.0, key="t3_offset")
    open_tijd = st.text_input("Lokale beursopeningstijd (HH:MM)", value="09:30", key="t3_tijd")

    st.markdown("**Magnificent 7 — first trade dates** (pas aan indien nodig)")
    default_mag7 = pd.DataFrame({
        "Ticker": ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA"],
        "First trade date": ["1980-12-12", "1986-03-13", "1997-05-15", "2004-08-19", "2012-05-18", "1999-01-22", "2010-06-29"],
    })
    mag7_df = st.data_editor(default_mag7, num_rows="dynamic", use_container_width=True, key="t3_mag7")

    st.markdown("**Controlegroep — vul zelf aan met 'gewone' bedrijven (géén 100-baggers)**")
    default_controle = pd.DataFrame({"Ticker": [], "First trade date": []})
    controle_df = st.data_editor(default_controle, num_rows="dynamic", use_container_width=True, key="t3_controle")
    st.caption("Hoe groter en willekeuriger deze groep (30-50+), hoe betrouwbaarder de vergelijking.")

    if st.button("Analyseer", key="t3_run", type="primary"):
        def bereken_percentage(df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
            rows = []
            n_met = 0
            for _, row in df.iterrows():
                ticker, ftd = row.get("Ticker"), row.get("First trade date")
                if not ticker or not ftd:
                    continue
                try:
                    posities = first_trade_posities(str(ftd), open_tijd, beurs_lat, beurs_lon, utc_offset)
                    aspect = aspect_between(posities["Jupiter"], posities["Pluto"], orb)
                except Exception as e:
                    rows.append({"Ticker": ticker, "First trade": ftd, "Resultaat": f"fout: {e}"})
                    continue
                if aspect:
                    n_met += 1
                rows.append({"Ticker": ticker, "First trade": ftd, "Resultaat": aspect if aspect else "geen aspect"})
            n_totaal = len(rows)
            pct = 100.0 * n_met / n_totaal if n_totaal else float("nan")
            return pct, pd.DataFrame(rows)

        with st.spinner("Ascendanten en planeetposities berekenen..."):
            pct_mag7, tabel_mag7 = bereken_percentage(mag7_df)
            pct_controle, tabel_controle = bereken_percentage(controle_df)

        colA, colB = st.columns(2)
        with colA:
            st.markdown("**Magnificent 7**")
            st.dataframe(tabel_mag7, use_container_width=True, hide_index=True)
        with colB:
            st.markdown("**Controlegroep**")
            if tabel_controle.empty:
                st.info("Vul de controlegroep hierboven in om te kunnen vergelijken.")
            else:
                st.dataframe(tabel_controle, use_container_width=True, hide_index=True)

        if not np.isnan(pct_controle):
            fig = go.Figure(go.Bar(
                x=["Magnificent 7", "Controlegroep"], y=[pct_mag7, pct_controle],
                marker_color=[ACCENT_CYAN, "#4A5578"],
                text=[f"{pct_mag7:.1f}%", f"{pct_controle:.1f}%"], textposition="outside",
            ))
            dark_layout(fig, "Percentage met Jupiter-Pluto aspect in first-trade-chart")
            st.plotly_chart(fig, use_container_width=True)

            verschil = abs(pct_mag7 - pct_controle)
            if verschil < 15:
                st.warning(
                    f"Verschil is klein ({verschil:.1f} procentpunt) — dit ondersteunt NIET de claim "
                    "dat 100-baggers vaker een Jupiter-Pluto aspect hebben."
                )
            else:
                st.info(
                    f"Verschil van {verschil:.1f} procentpunt — met deze steekproefgrootte nog geen bewijs "
                    "van significantie. Vul een grotere controlegroep in."
                )
        elif not tabel_mag7.empty:
            st.metric("Magnificent 7 — % met Jupiter-Pluto aspect", f"{pct_mag7:.1f}%")
            st.caption("Zonder controlegroep is dit percentage op zich niet te interpreteren.")

# ---------------------------------------------------------------------------
# TAB 4 — Wyckoff / Volumeprofiel
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Candlestick + volumeprofiel + RSI — hulpmiddel voor Wyckoff-lezing")
    st.caption(
        "Dit detecteert GEEN Wyckoff-fases automatisch (Preliminary Support, Selling Climax, Spring, "
        "Sign of Strength, ...) — dat vereist interpretatie door een mens. Het toont wel de bouwstenen "
        "die daarvoor gebruikt worden: waar het meeste volume verhandeld is (Point of Control, gele lijn), "
        "de Value Area (70% van het volume, gearceerde zone) en RSI voor momentum."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        ticker4 = st.text_input("Ticker", value="RXRX", key="t4_ticker")
    with col2:
        start4 = st.date_input("Startdatum", value=datetime.today() - timedelta(days=365), key="t4_start")
    with col3:
        eind4 = st.date_input("Einddatum", value=datetime.today(), key="t4_eind")

    col4, col5, col6 = st.columns(3)
    with col4:
        bins4 = st.slider("Aantal prijsbins (volumeprofiel)", 10, 60, 28, key="t4_bins")
    with col5:
        ma_kort = st.number_input("Kort voortschrijdend gemiddelde (dagen)", value=20, min_value=2, key="t4_ma_kort")
    with col6:
        ma_lang = st.number_input("Lang voortschrijdend gemiddelde (dagen)", value=50, min_value=5, key="t4_ma_lang")

    if st.button("Analyseer", key="t4_run", type="primary"):
        with st.spinner("Koersdata ophalen en volumeprofiel berekenen..."):
            df = ohlcv_data(ticker4, str(start4), str(eind4))

        if df.empty or len(df) < 10:
            st.error(f"Onvoldoende koersdata gevonden voor {ticker4}.")
        else:
            df[f"MA{ma_kort}"] = df["Close"].rolling(int(ma_kort)).mean()
            df[f"MA{ma_lang}"] = df["Close"].rolling(int(ma_lang)).mean()
            df["RSI"] = compute_rsi(df["Close"])
            profiel = compute_volume_profile(df, bins=bins4)

            laatste_prijs = float(df["Close"].iloc[-1])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Laatste koers", f"${laatste_prijs:.2f}")
            c2.metric("Point of Control (POC)", f"${profiel['poc']:.2f}")
            c3.metric("Value Area", f"${profiel['va_low']:.2f} – ${profiel['va_high']:.2f}")
            c4.metric("RSI (laatste)", f"{df['RSI'].iloc[-1]:.1f}")

            if laatste_prijs > profiel["va_high"]:
                st.info("Koers noteert BOVEN de Value Area — mogelijk in prijsontdekking naar hogere niveaus (of overextended).")
            elif laatste_prijs < profiel["va_low"]:
                st.info("Koers noteert ONDER de Value Area — mogelijk zwakte, of een test van eerdere steun.")
            else:
                st.info("Koers noteert BINNEN de Value Area — het gebied waar de meeste consensus/handel plaatsvond.")

            fig = make_subplots(
                rows=2, cols=2,
                shared_yaxes=False,
                column_widths=[0.82, 0.18],
                row_heights=[0.7, 0.3],
                specs=[[{"type": "candlestick"}, {"type": "bar", "rowspan": 2}],
                       [{"type": "scatter"}, None]],
                horizontal_spacing=0.02, vertical_spacing=0.06,
            )

            fig.add_trace(go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                increasing_line_color=ACCENT_GREEN, decreasing_line_color=ACCENT_MAGENTA,
                name=ticker4,
            ), row=1, col=1)

            fig.add_trace(go.Scatter(x=df.index, y=df[f"MA{ma_kort}"], line=dict(color=ACCENT_CYAN, width=1.5), name=f"MA{ma_kort}"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df.index, y=df[f"MA{ma_lang}"], line=dict(color=ACCENT_PURPLE, width=1.5), name=f"MA{ma_lang}"), row=1, col=1)

            fig.add_hrect(y0=profiel["va_low"], y1=profiel["va_high"], row=1, col=1,
                          fillcolor="rgba(0,229,255,0.08)", line_width=0)
            fig.add_hline(y=profiel["poc"], row=1, col=1, line=dict(color="#FFD84D", width=1.5, dash="dot"),
                          annotation_text="POC", annotation_font_color="#FFD84D")

            fig.add_trace(go.Bar(
                x=profiel["volumes"], y=profiel["centers"], orientation="h",
                marker=dict(color=profiel["volumes"], colorscale=[[0, "#1b2340"], [1, ACCENT_CYAN]]),
                showlegend=False,
            ), row=1, col=2)

            fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], line=dict(color=ACCENT_MAGENTA, width=1.5), name="RSI"), row=2, col=1)
            fig.add_hline(y=70, row=2, col=1, line=dict(color="rgba(255,255,255,0.25)", dash="dash"))
            fig.add_hline(y=30, row=2, col=1, line=dict(color="rgba(255,255,255,0.25)", dash="dash"))

            dark_layout(fig, f"{ticker4} — Candlestick, volumeprofiel & RSI", height=680)
            fig.update_layout(xaxis_rangeslider_visible=False, showlegend=True)
            fig.update_yaxes(title_text="Koers ($)", row=1, col=1)
            fig.update_yaxes(title_text="RSI", row=2, col=1, range=[0, 100])
            fig.update_xaxes(title_text="Volume", row=1, col=2)

            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                "**Hoe dit te lezen voor een Wyckoff-achtige interpretatie (dit blijft mensenwerk):**\n"
                "- Een lange consolidatie rond of net onder de Value Area, gevolgd door een korte doorbraak "
                "onder de laagste steun met snel herstel ('spring'), wordt door Wyckoff-analisten vaak gezien "
                "als een mogelijk accumulatiesignaal.\n"
                "- Een doorbraak boven de POC/Value Area met toenemend volume en RSI die niet meteen "
                "overbought (>70) raakt, wordt vaak gelezen als 'Sign of Strength'.\n"
                "- Dit script wijst je alleen de zones aan — de fase-labeling vereist dat je het patroon "
                "zelf beoordeelt, bij voorkeur i.c.m. het nieuws/de fundamentals rond die periode."
            )

st.markdown("---")
st.caption(
    "Elke p-waarde boven ~0.05 (of boven de Bonferroni-gecorrigeerde drempel bij meerdere tests) "
    "betekent dat het patroon niet te onderscheiden is van toeval. Dit is geen financieel advies."
)
