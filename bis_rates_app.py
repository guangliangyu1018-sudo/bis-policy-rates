# -*- coding: utf-8 -*-
import io
import re
import time
import zipfile
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

# ================= App Config =================
st.set_page_config(page_title="BIS Policy Rates — Correlation & Betas", layout="wide")

# ================== Data sources ==================
# SDMX (same backend as BIS table view)
SDMX_TRY = [
    "https://stats.bis.org/api/v1/data/WS_CBPOL/{key}?startPeriod={start}&endPeriod={end}&format=csv",
    "https://stats.bis.org/api/v1/data/BIS,WS_CBPOL,1.0/{key}?startPeriod={start}&endPeriod={end}&format=csv",
]
# Bulk CSV (fresh, large)
BIS_BULK_CSV_COL_ZIP = "https://data.bis.org/static/bulk/WS_CBPOL_csv_col.zip"
# Excel fallback (can be older)
BIS_XLSX_URL = "https://www.bis.org/statistics/cbpol/cbpol.xlsx"
SHEET_NAME   = "Monthly Series"
SKIP_ROWS    = 3

# ================= Logic knobs =================
MIN_NONNA     = 3
DEFAULT_START = pd.Timestamp("2020-01-01")
DEFAULT_END   = pd.Timestamp("2025-09-30")

# ============== Mapping (show Euro area as U2) ==============
CODE_TO_NAME_CCY = {
    # Americas
    "US": ("United States", "USD"), "CA": ("Canada", "CAD"),
    "BR": ("Brazil", "BRL"), "AR": ("Argentina", "ARS"),
    "CL": ("Chile", "CLP"), "CO": ("Colombia", "COP"),
    "MX": ("Mexico", "MXN"), "PE": ("Peru", "PEN"),
    # Europe (non-euro first)
    "GB": ("United Kingdom", "GBP"), "CH": ("Switzerland", "CHF"),
    "CZ": ("Czechia", "CZK"), "DK": ("Denmark", "DKK"),
    "NO": ("Norway", "NOK"), "SE": ("Sweden", "SEK"),
    "PL": ("Poland", "PLN"), "HU": ("Hungary", "HUF"),
    "RO": ("Romania", "RON"), "BG": ("Bulgaria", "BGN"),
    "IS": ("Iceland", "ISK"),
    # Euro area aggregate — expose as U2
    "U2": ("Euro area", "EUR"),
    # Asia-Pacific
    "JP": ("Japan", "JPY"), "CN": ("China", "CNY"),
    "HK": ("Hong Kong SAR", "HKD"), "KR": ("Korea", "KRW"),
    "TW": ("Chinese Taipei", "TWD"), "SG": ("Singapore", "SGD"),
    "AU": ("Australia", "AUD"), "NZ": ("New Zealand", "NZD"),
    "ID": ("Indonesia", "IDR"), "IN": ("India", "INR"),
    "MY": ("Malaysia", "MYR"), "TH": ("Thailand", "THB"),
    "PH": ("Philippines", "PHP"), "VN": ("Viet Nam", "VND"),
    # Middle East / Africa
    "IL": ("Israel", "ILS"), "SA": ("Saudi Arabia", "SAR"),
    "AE": ("United Arab Emirates", "AED"), "TR": ("Turkiye", "TRY"),
    "ZA": ("South Africa", "ZAR"), "EG": ("Egypt", "EGP"),
    # Common euro members (not default-selected)
    "DE": ("Germany", "EUR"), "FR": ("France", "EUR"), "IT": ("Italy", "EUR"),
    "ES": ("Spain", "EUR"), "NL": ("Netherlands", "EUR"), "BE": ("Belgium", "EUR"),
    "FI": ("Finland", "EUR"), "IE": ("Ireland", "EUR"), "AT": ("Austria", "EUR"),
    "PT": ("Portugal", "EUR"), "GR": ("Greece", "EUR"), "LU": ("Luxembourg", "EUR"),
    "SK": ("Slovakia", "EUR"), "SI": ("Slovenia", "EUR"), "EE": ("Estonia", "EUR"),
    "LV": ("Latvia", "EUR"), "LT": ("Lithuania", "EUR"), "HR": ("Croatia", "EUR"),
}
NAME_TO_CODE_HINT = {
    "Euro area": "U2", "United States": "US", "United Kingdom": "GB",
    "Czechia": "CZ", "Korea": "KR", "Hong Kong": "HK", "Hong Kong SAR": "HK", "Turkiye": "TR",
}

# ================= Helpers =================
def normalize_series_labels(columns):
    """Map wide headers to (code, display label). Accepts 'M:US', 'US', 'U2', etc."""
    codes, labels, meta = [], [], {}
    for col in columns:
        raw = str(col).strip()
        m = re.match(r"^[A-Z]:([A-Z0-9]{2})$", raw)  # 'M:US'
        if m:
            code = m.group(1)
        elif raw in NAME_TO_CODE_HINT:
            code = NAME_TO_CODE_HINT[raw]
        elif re.fullmatch(r"[A-Z0-9]{2}", raw):
            code = raw
        else:
            code = raw
        if code in CODE_TO_NAME_CCY:
            name, ccy = CODE_TO_NAME_CCY[code]
        else:
            name, ccy = raw, "UNK"
        labels.append(f"{name} ({ccy})")
        codes.append(code)
        meta[code] = (name, ccy, raw)
    return codes, labels, meta

def compute_multi_factor_hedge(X: pd.Series, H: pd.DataFrame):
    """No-intercept OLS: minimize Var(X - H w)."""
    data = pd.concat([X] + [H[c] for c in H.columns], axis=1).dropna()
    if data.shape[0] < 3:
        return np.array([np.nan] * H.shape[1]), np.nan, np.nan
    y = data.iloc[:, 0].values.reshape(-1, 1)
    F = data.iloc[:, 1:].values
    w, *_ = np.linalg.lstsq(F, y, rcond=None)
    w = w.flatten()
    resid = y - F @ w.reshape(-1, 1)
    ss_res = float((resid**2).sum())
    ss_tot = float(((y - y.mean())**2).sum())
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    resid_std = float(np.sqrt(ss_res / max(1, (len(y) - len(w))))) if len(y) > len(w) else np.nan
    return w, r2, resid_std

def order_columns(labels, push_first=None):
    push_first = push_first or []
    first = [l for l in push_first if l in labels]
    rest = sorted([l for l in labels if l not in first])
    return first + rest

def _force_period_column(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a 'Period' column exists and is datetime64."""
    if "Period" in df.columns:
        df["Period"] = pd.to_datetime(df["Period"], errors="coerce")
        return df
    for c in df.columns:
        if np.issubdtype(df[c].dtype, np.datetime64):
            return df.rename(columns={c: "Period"})
    for cand in ["TIME_PERIOD", "time_period", "TIME", "time", "DATE", "date", "Period"]:
        if cand in df.columns:
            df["Period"] = pd.to_datetime(df[cand], errors="coerce")
            if cand != "Period":
                df = df.drop(columns=[cand])
            return df
    first = df.columns[0]
    df["Period"] = pd.to_datetime(df[first], errors="coerce")
    if first != "Period":
        df = df.drop(columns=[first])
    return df

def _http_get(url: str, timeout=60, no_cache=True) -> requests.Response:
    """GET with optional cache-busting & friendly UA."""
    if no_cache:
        ts = int(time.time())
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}_ts={ts}"
    headers = {"User-Agent": "Mozilla/5.0 (streamlit-app)"}
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r

def _sdmx_to_wide(csv_bytes: bytes) -> pd.DataFrame:
    """Convert SDMX CSV (many REF_AREA series) to wide levels: Period + M:<area>."""
    df = pd.read_csv(io.BytesIO(csv_bytes))
    up = {c: c.upper() for c in df.columns}
    df = df.rename(columns=up)
    if "FREQ" in df.columns:
        df = df[df["FREQ"].astype(str).str.upper().eq("M")].copy()
    date_col = next((c for c in ["TIME_PERIOD", "TIME", "PERIOD", "DATE"] if c in df.columns), None)
    ref_col  = next((c for c in ["REF_AREA", "REFAREA", "REF AREA"] if c in df.columns), None)
    val_col  = next((c for c in ["OBS_VALUE", "OBS VALUE", "VALUE"] if c in df.columns), None)
    if val_col is None:
        value_like = [c for c in df.columns if str(c).upper().endswith("VALUE")]
        val_col = value_like[0] if value_like else None
    if not (date_col and ref_col and val_col):
        raise ValueError("SDMX CSV missing expected columns.")
    tidy = pd.DataFrame({
        "Period": pd.to_datetime(df[date_col], errors="coerce"),
        "REF_AREA": df[ref_col].astype(str),
        "VALUE": pd.to_numeric(df[val_col], errors="coerce"),
    }).dropna(subset=["Period"])
    wide = tidy.pivot_table(index="Period", columns="REF_AREA", values="VALUE", aggfunc="last")
    wide = wide.sort_index().reset_index()
    if "XM" in wide.columns and "U2" not in wide.columns:  # harmonize Euro area
        wide = wide.rename(columns={"XM": "U2"})
    wide.columns = ["Period"] + [f"M:{c}" for c in wide.columns if c != "Period"]
    for c in wide.columns:
        if c != "Period":
            wide[c] = pd.to_numeric(wide[c], errors="coerce")
    return _force_period_column(wide).dropna(subset=["Period"])

def _load_from_bulk_zip(zip_bytes: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(zf.open(csv_name))
    up = {c: c.upper() for c in df.columns}
    df = df.rename(columns=up)
    if "FREQ" in df.columns:
        df = df[df["FREQ"].astype(str).str.upper().eq("M")].copy()
    date_col = next((c for c in ["TIME_PERIOD", "TIME", "PERIOD", "DATE"] if c in df.columns), None)
    ref_col  = next((c for c in ["REF_AREA", "REFAREA", "REF AREA"] if c in df.columns), None)
    val_col  = next((c for c in ["OBS_VALUE", "OBS VALUE", "VALUE"] if c in df.columns), None)
    if val_col is None:
        value_like = [c for c in df.columns if str(c).upper().endswith("VALUE")]
        val_col = value_like[0] if value_like else None
    tidy = pd.DataFrame({
        "Period": pd.to_datetime(df[date_col], errors="coerce"),
        "REF_AREA": df[ref_col].astype(str),
        "VALUE": pd.to_numeric(df[val_col], errors="coerce"),
    }).dropna(subset=["Period"])
    wide = tidy.pivot_table(index="Period", columns="REF_AREA", values="VALUE", aggfunc="last")
    wide = wide.sort_index().reset_index()
    if "XM" in wide.columns and "U2" not in wide.columns:
        wide = wide.rename(columns={"XM": "U2"})
    wide.columns = ["Period"] + [f"M:{c}" for c in wide.columns if c != "Period"]
    for c in wide.columns:
        if c != "Period":
            wide[c] = pd.to_numeric(wide[c], errors="coerce")
    return _force_period_column(wide).dropna(subset=["Period"])

@st.cache_data(show_spinner=False)
def load_bis_wide_levels(start: str, end: str):
    """
    Try SDMX (CSV) for the requested window; fall back to bulk CSV zip; then XLSX.
    Returns: (wide_levels_df, source_used, raw_min, raw_max)
    """
    # 1) SDMX — request ALL monthly REF_AREA series
    for template in SDMX_TRY:
        key = "M"  # monthly, all REF_AREA
        url = template.format(key=key, start=start[:7], end=end[:7])
        try:
            r = _http_get(url)
            wide = _sdmx_to_wide(r.content)
            raw_min = pd.to_datetime(wide["Period"]).min()
            raw_max = pd.to_datetime(wide["Period"]).max()
            return wide, f"SDMX CSV ({url.split('/data/')[1].split('?')[0]})", raw_min, raw_max
        except Exception:
            pass

    # 2) Bulk ZIP
    try:
        r = _http_get(BIS_BULK_CSV_COL_ZIP)
        wide = _load_from_bulk_zip(r.content)
        raw_min = pd.to_datetime(wide["Period"]).min()
        raw_max = pd.to_datetime(wide["Period"]).max()
        return wide, "Bulk CSV ZIP", raw_min, raw_max
    except Exception:
        pass

    # 3) XLSX fallback
    bio = _http_get(BIS_XLSX_URL).content
    df = pd.read_excel(io.BytesIO(bio), sheet_name=SHEET_NAME, skiprows=SKIP_ROWS)
    df = _force_period_column(df).dropna(subset=["Period"])
    for c in df.columns:
        if c != "Period":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "M:XM" in df.columns and "M:U2" not in df.columns:
        df = df.rename(columns={"M:XM": "M:U2"})
    raw_min = pd.to_datetime(df["Period"]).min()
    raw_max = pd.to_datetime(df["Period"]).max()
    return df, "Excel fallback", raw_min, raw_max

def filter_levels_by_horizon(df_levels: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp):
    df_levels = _force_period_column(df_levels).dropna(subset=["Period"])
    return df_levels[(df_levels["Period"] >= start) & (df_levels["Period"] <= end)].sort_values("Period").copy()

def compute_deltas_from_levels(df_levels_h: pd.DataFrame):
    if df_levels_h.empty:
        return df_levels_h
    cols = [c for c in df_levels_h.columns if c != "Period"]
    df_delta = df_levels_h.copy()
    if cols:
        df_delta[cols] = df_levels_h[cols].diff()
    df_delta = df_delta.iloc[1:, :]
    keep = [c for c in cols if df_delta[c].notna().sum() >= MIN_NONNA and df_delta[c].std(skipna=True) > 0]
    return df_delta[["Period"] + keep] if keep else df_levels_h[["Period"]].copy()

# ================= UI =================
# (Keep minimal headings; none for the rate graph as requested)
st.title("BIS Central Bank Policy Rates — Correlation & Betas")

with st.sidebar:
    st.header("Settings")

    colA, colB = st.columns(2)
    with colA:
        start_date = st.date_input("Start", DEFAULT_START).strftime("%Y-%m-%d")
    with colB:
        end_date   = st.date_input("End", DEFAULT_END).strftime("%Y-%m-%d")
    START = pd.Timestamp(start_date)
    END   = pd.Timestamp(end_date)

# Load (SDMX → bulk → xlsx)
try:
    levels_wide, source_used, raw_min, raw_max = load_bis_wide_levels(start=start_date, end=end_date)
except Exception as e:
    st.error(f"Failed to load BIS data: {e}")
    st.stop()

st.sidebar.caption(f"Source: {source_used}")
st.sidebar.caption(f"Available range: {raw_min.date()} → {raw_max.date()}")

# Strict horizon & deltas
levels_h = filter_levels_by_horizon(levels_wide, START, END)
if levels_h.empty or ("Period" not in levels_h.columns) or (len(levels_h.columns) <= 1):
    st.error("No usable data in this horizon. Try expanding the date range.")
    st.stop()

deltas_h = compute_deltas_from_levels(levels_h)

# Labels from levels (ensures U2)
raw_cols_levels = [c for c in levels_h.columns if c != "Period"]
codes, labels, meta = normalize_series_labels(raw_cols_levels)
raw_to_label = dict(zip(raw_cols_levels, labels))
raw_to_code  = dict(zip(raw_cols_levels, codes))

# Defaults: USD, U2(EUR), GBP, AUD, CAD, DKK, CHF, SEK, HKD
default_codes = ["US", "U2", "GB", "AU", "CA", "DK", "CH", "SE", "HK"]
default_labels = []
for raw in raw_cols_levels:
    code = raw_to_code.get(raw, raw)
    if code in default_codes and raw in raw_to_label:
        default_labels.append(raw_to_label[raw])

# Selection
levels_lab = levels_h.rename(columns=raw_to_label)
deltas_lab = deltas_h.rename(columns={c: raw_to_label.get(c, c) for c in deltas_h.columns})

all_labels = sorted([raw_to_label[c] for c in raw_cols_levels])
selected_labels = st.sidebar.multiselect(
    "Currencies to include",
    options=all_labels,
    default=sorted(set(default_labels)) if default_labels else all_labels
)

keep_levels = ["Period"] + [c for c in selected_labels if c in levels_lab.columns]
mat_levels = levels_lab[keep_levels]

avail_for_corr = [c for c in selected_labels if c in deltas_lab.columns and c != "Period"]
mat_deltas = deltas_lab[["Period"] + avail_for_corr] if avail_for_corr else deltas_lab[["Period"]].copy()

# Factor defaults
prefer = [lbl for lbl in [
    "United States (USD)", "Euro area (EUR)", "United Kingdom (GBP)",
    "Australia (AUD)", "Canada (CAD)", "Denmark (DKK)",
    "Switzerland (CHF)", "Sweden (SEK)", "Hong Kong SAR (HKD)"]
    if lbl in avail_for_corr
]
default_factors = prefer if prefer else avail_for_corr[:3]
factors = st.sidebar.multiselect(
    "Hedge factors (betas computed vs these, using Δ)",
    options=avail_for_corr,
    default=default_factors,
)

# ========== Correlation (table only) ==========
st.subheader("Correlation of Monthly Policy-Rate Changes (Δ)")
if len(avail_for_corr) < 2:
    st.info("Need at least two Δ series to compute a correlation matrix.")
else:
    order_first = [x for x in ["United States (USD)", "Euro area (EUR)", "United Kingdom (GBP)"] if x in avail_for_corr]
    corr_order = order_columns(avail_for_corr, push_first=order_first)
    corr_df = mat_deltas[avail_for_corr].corr().reindex(index=corr_order, columns=corr_order)
    st.dataframe(corr_df, use_container_width=True)
    st.download_button(
        label="Download correlation CSV",
        data=corr_df.to_csv().encode("utf-8"),
        file_name="correlation_matrix_delta.csv",
        mime="text/csv"
    )

st.markdown("---")

# ========== Interactive Rates Viewer (NO headers/titles as requested) ==========
if len(mat_levels.columns) > 1:
    # Show table & download
    st.dataframe(mat_levels, use_container_width=True)
    st.download_button(
        label="Download levels CSV",
        data=mat_levels.to_csv(index=False).encode("utf-8"),
        file_name="policy_rates_levels.csv",
        mime="text/csv"
    )

    fig = go.Figure()
    for col in mat_levels.columns:
        if col == "Period":
            continue
        fig.add_trace(go.Scatter(
            x=mat_levels["Period"], y=mat_levels[col],
            mode="lines", name=col,
            hovertemplate="<b>%{y:.2f}%</b><br>%{x|%Y-%m}<extra>" + col + "</extra>"
        ))
    fig.update_layout(
        margin=dict(l=20, r=20, t=5, b=20),   # tiny top margin, effectively no title/header
        hovermode="x unified",
        xaxis=dict(
            rangeselector=dict(
                buttons=list([
                    dict(count=12, label="1Y", step="month", stepmode="backward"),
                    dict(count=24, label="2Y", step="month", stepmode="backward"),
                    dict(count=36, label="3Y", step="month", stepmode="backward"),
                    dict(step="all", label="All")
                ])
            ),
            rangeslider=dict(visible=True),
            type="date"
        ),
        yaxis_title=None,
        showlegend=True,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})
else:
    st.info("Select at least one currency to view levels.")

st.markdown("---")

# ========== Betas (no-intercept OLS) ==========
st.subheader("Hedge Ratios (Betas) and R² — No-Intercept OLS vs Selected Factors (Δ)")
if not factors:
    st.warning("Pick at least one factor above to compute betas.")
else:
    if len(avail_for_corr) <= 1:
        st.info("Not enough Δ series for regression in this horizon.")
    else:
        H = mat_deltas[factors].copy()
        targets = [c for c in avail_for_corr if c not in factors]
        rows = []
        for tgt in targets:
            X = mat_deltas[tgt]
            data = pd.concat([X] + [H[c] for c in H.columns], axis=1).dropna()
            if data.shape[0] < 3:
                continue
            y = data.iloc[:, 0].values.reshape(-1, 1)
            F = data.iloc[:, 1:].values
            w, *_ = np.linalg.lstsq(F, y, rcond=None)
            w = w.flatten()
            resid = y - (F @ w.reshape(-1, 1))
            ss_res = float((resid**2).sum())
            ss_tot = float(((y - y.mean())**2).sum())
            r2 = 1 - ss_res/ss_tot if ss_tot > 0 else np.nan
            row = {"target": tgt, "R2": r2}
            for i, fac in enumerate(H.columns):
                row[f"beta_{fac}"] = w[i] if i < len(w) else np.nan
            rows.append(row)

        if rows:
            betas_df = pd.DataFrame(rows)
            beta_cols = [c for c in betas_df.columns if c.startswith("beta_")]
            betas_df = betas_df[["target"] + beta_cols + ["R2"]].sort_values("target")
            st.dataframe(betas_df, use_container_width=True)
            st.download_button(
                label="Download hedge ratios (betas) CSV",
                data=betas_df.to_csv(index=False).encode("utf-8"),
                file_name="hedge_ratios_vs_selected_factors.csv",
                mime="text/csv"
            )
        else:
            st.info("No targets left after removing selected factors (or insufficient data).")
