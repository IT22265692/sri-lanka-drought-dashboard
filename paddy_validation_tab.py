"""
paddy_validation_tab.py
=======================
"Validation evidence" section of the Paddy seasons page: how the season drought indices line up with the DCS
paddy outcomes. It only reads the saved outputs of paddy_validation.py and paddy_validation_extra.py in
paddy_validation_outputs/; no statistic is recomputed here. A missing file shows a short notice and the rest of
the section still renders.

    render_validation_evidence()   the whole section, inside one collapsed expander
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme
import ui

BASE = Path("paddy_validation_outputs")
FILES = {
    "results": "results.md",
    "pooled": "pooled_spearman_all_runs.csv",
    "side": "pooled_season_mean_periods_side_by_side.csv",
    "sens": "pooled_season_mean_sensitivity_flags_floods.csv",
    "cont": "contingency_season_mean.csv",
    "auc": "extra/auc_lowest_third.csv",
    "events": "extra/event_comparison.csv",
    "stages": "extra/stage_spearman_detrended.csv",
}
OUTCOMES = {"log_production": "Production (log)", "avg_yield_kg_per_ha": "Average yield",
            "harvest_ratio": "Harvested / sown ratio"}
PERIODS = {"all": "All seasons", "to_Yala_2018": "To Yala 2018", "from_Maha_2018_19": "From Maha 2018/19"}
INDEX_ORDER = ["SPI-1", "SPI-3", "SSI-1", "SSI-3", "MSDI-3 (published)"]
STAGES = {"stage_vegetative": "Vegetative", "stage_reproductive": "Reproductive", "stage_ripening": "Ripening"}
ALPHA = 0.05
SIG_FILL = ui.hex_rgba(ui.WARNING, 0.18)    # soft amber behind p < 0.05 cells

VERDICT = ("In <b>Yala</b>, wetter seasons go with higher production and a higher harvested share (a moderate "
           "positive association). In <b>Maha</b> there is no clear overall association. The published "
           "<b>MSDI-3</b> shows none. All results are associations, not causes.")
HOW_TO_READ = [
    "**Source.** District paddy statistics from the Department of Census and Statistics (DCS), Maha 2004/05 to "
    "Maha 2024/25 and Yala 2005 to Yala 2024; printed values only.",
    "**Seasons.** CBSL windows: Yala April to August, Maha September to March. Maha is named by the year it starts.",
    "**Method.** Index and outcome are detrended with a straight line in year for each district and season; "
    "Spearman rho is pooled over districts. The p-value comes from a block permutation that shuffles years jointly "
    "for all districts (5000 permutations), so the smallest possible p is 0.0002.",
    "**Assumptions.** Stage months (vegetative, reproductive, ripening) are assumed windows still to be checked "
    "against a crop calendar. Flood flags are national and mapped to seasons by assumption.",
    "**2018 break.** From Maha 2018/19 the Mahaweli 'H' and Uda Walawe areas are reported inside the districts; "
    "before that they are separate rows. The period switch shows whether results depend on this.",
    "**Mahaweli H** and Uda Walawe rows are kept separate and are not correlated (they have no index series).",
    "**Associations only.** Many tests were run, so a single p-value just under 0.05 is weak evidence.",
]


# =============================================================================
# 1. READING THE SAVED OUTPUTS
# =============================================================================

def read(name: str, base: Path | None = None):
    """One saved output: a DataFrame for CSVs, text for results.md, or None if the file is missing."""
    path = (base or BASE) / FILES[name]
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8") if path.suffix == ".md" else pd.read_csv(path)


@st.cache_data(show_spinner=False)
def _load_all(base: str, stamp: tuple) -> dict:
    """Every saved output, cached until a file changes (stamp = modification times)."""
    return {k: read(k, Path(base)) for k in FILES}


def load_all(base: Path | None = None) -> dict:
    """The saved outputs as a dict; missing files are None."""
    b = base or BASE
    stamp = tuple((b / f).stat().st_mtime if (b / f).exists() else 0.0 for f in FILES.values())
    return _load_all(str(b), stamp)


def missing_notice(label: str, name: str):
    """A short notice in place of a block whose file is missing."""
    st.info(f"{label}: `{BASE / FILES[name]}` not found, so this part is not shown.", icon=":material/info:")


def fmt_p(p) -> str:
    """p-value as text with four decimals."""
    return "n/a" if pd.isna(p) else f"{p:.4f}"


def highlight_p(df: pd.DataFrame, p_cols: list[str]):
    """Styler that fills the whole row in soft amber when one of its p-values is below 0.05."""
    def colour(row):
        sig = any(pd.notna(row[c]) and row[c] < ALPHA for c in p_cols)
        return [f"background-color: {SIG_FILL}" if sig else ""] * len(row)
    return df.style.apply(colour, axis=1).format(precision=4, na_rep="n/a")


# =============================================================================
# 2. BLOCKS
# =============================================================================

def headline(data: dict):
    """Verdict card, with the supporting Yala and MSDI numbers read from the pooled table."""
    ui.note(VERDICT)
    pooled = data["pooled"]
    if pooled is None:
        missing_notice("Headline numbers", "pooled")
        return
    m = pooled[(pooled["feature"] == "mean") & (pooled["version"] == "detrended") & (pooled["period"] == "all")
               & (pooled["flagged_cells"] == "included") & (pooled["flood_seasons"] == "included")]
    cards = []
    for season, oc in (("Yala", "log_production"), ("Yala", "harvest_ratio"), ("Maha", "log_production")):
        g = m[(m["season"] == season) & (m["outcome"] == oc) & ~m["index"].str.startswith("MSDI")]
        if g.empty:
            continue
        cards.append({"label": f"{season}: {OUTCOMES[oc].lower()}",
                      "value": f"{g['rho_pooled'].min():+.2f} to {g['rho_pooled'].max():+.2f}",
                      "sub": f"rho, SPI and SSI season means; p from {fmt_p(g['p_block_perm'].min())} to "
                             f"{fmt_p(g['p_block_perm'].max())}; n = {int(g['n_pairs'].iloc[0])}"})
    g = m[m["index"].str.startswith("MSDI")]
    if not g.empty:
        cards.append({"label": "Published MSDI-3, both seasons", "value":
                      f"{g['rho_pooled'].min():+.2f} to {g['rho_pooled'].max():+.2f}",
                      "sub": f"rho over all outcomes; smallest p {fmt_p(g['p_block_perm'].min())}"})
    if cards:
        ui.kpi_cards(cards)
    st.caption("Season mean, detrended, all seasons, flagged cells and flood seasons included.")


def results_table(data: dict):
    """Pooled Spearman for the chosen season, outcome and period: rho, permutation p and n per index."""
    st.markdown("#### Season-mean results")
    c1, c2, c3 = st.columns(3)
    season = c1.segmented_control("Season", ["Yala", "Maha"], default="Yala", key="pv_season") or "Yala"
    outcome = c2.selectbox("Outcome", list(OUTCOMES), format_func=OUTCOMES.get, key="pv_outcome")
    period = c3.selectbox("Period", list(PERIODS), format_func=PERIODS.get, key="pv_period")
    pooled = data["pooled"]
    if pooled is None:
        missing_notice("Results table", "pooled")
        return season, outcome, period
    m = pooled[(pooled["feature"] == "mean") & (pooled["version"] == "detrended") & (pooled["season"] == season)
               & (pooled["outcome"] == outcome) & (pooled["period"] == period)
               & (pooled["flagged_cells"] == "included") & (pooled["flood_seasons"] == "included")]
    t = (m.set_index("index").reindex([i for i in INDEX_ORDER if i in set(m["index"])])
         [["rho_pooled", "p_block_perm", "n_pairs", "n_districts", "n_years"]]
         .rename(columns={"rho_pooled": "rho", "p_block_perm": "p (block permutation)", "n_pairs": "n pairs",
                          "n_districts": "districts", "n_years": "seasons"}))
    st.dataframe(highlight_p(t, ["p (block permutation)"]), width="stretch")
    st.caption("Shaded: p < 0.05. The pooled table holds 5,400 tests (indices, features, outcomes, seasons, "
               "versions, periods and exclusions), so some p-values under 0.05 are expected by chance alone.")

    with st.expander("Sensitivity: without flagged cells or flood seasons (all seasons)"):
        sens = data["sens"]
        if sens is None:
            missing_notice("Sensitivity table", "sens")
        else:
            s = sens[(sens["season"] == season) & (sens["outcome"] == outcome)]
            s = s.assign(index=pd.Categorical(s["index"], INDEX_ORDER, ordered=True)).sort_values(
                ["index", "flagged_cells", "flood_seasons"])
            st.dataframe(highlight_p(s[["index", "flagged_cells", "flood_seasons", "rho_pooled", "p_block_perm",
                                        "n_pairs"]].reset_index(drop=True), ["p_block_perm"]),
                         width="stretch", hide_index=True)
    with st.expander("Threshold-free skill (AUC) and contingency counts"):
        auc = data["auc"]
        if auc is None:
            missing_notice("AUC table", "auc")
        else:
            a = auc[(auc["season"] == season) & (auc["outcome"] == outcome)]
            st.dataframe(a[["index", "feature", "auc", "ci95_low", "ci95_high", "ci_excludes_0_5", "n_seasons",
                            "n_lowest_third"]].reset_index(drop=True), width="stretch", hide_index=True)
            st.caption("AUC for seasons in the lowest third of the detrended outcome (all seasons). 0.5 = no skill; "
                       "the 95% interval is a block bootstrap over years.")
        cont = data["cont"]
        if cont is None:
            missing_notice("Contingency table", "cont")
        else:
            c = cont[(cont["season"] == season) & (cont["outcome"] == outcome) & (cont["period"] == period)]
            st.dataframe(c[["index", "dry_if_season_mean_at_or_below", "cut_source", "hits", "misses",
                            "false_alarms", "correct_rejections", "n", "hit_rate", "false_alarm_rate"]]
                         .reset_index(drop=True), width="stretch", hide_index=True)
    return season, outcome, period


def scatter_viewer():
    """Pick an index and outcome and show the saved scatter plot."""
    st.markdown("#### Scatter plots")
    c1, c2 = st.columns(2)
    idx = c1.selectbox("Index", INDEX_ORDER, key="pv_sc_index")
    oc = c2.selectbox("Outcome", list(OUTCOMES), format_func=OUTCOMES.get, key="pv_sc_outcome")
    path = BASE / "scatter" / f"{idx.split(' ')[0]}_{oc}.png"
    if not path.exists():
        st.info(f"Scatter plot `{path}` not found.", icon=":material/info:")
        return
    st.image(str(path), width="stretch",
             caption="Detrended season-mean index against the detrended outcome, all districts and seasons; "
                     "Maha left, Yala right.")


def event_table(data: dict):
    """Documented drought seasons (Sheet1) and flood seasons against other seasons."""
    st.markdown("#### Documented drought and flood seasons")
    ev = data["events"]
    if ev is None:
        missing_notice("Drought-season comparison", "events")
        return
    t = ev[["comparison", "season_rule", "flood_seasons", "season", "outcome", "n_flagged_seasons",
            "n_other_seasons", "median_flagged", "median_other", "median_difference", "p_block_perm"]].copy()
    t["outcome"] = t["outcome"].map(OUTCOMES).fillna(t["outcome"])
    st.dataframe(highlight_p(t, ["p_block_perm"]), width="stretch", hide_index=True)
    st.caption("Median detrended outcome in flagged seasons against all other seasons of the same districts. "
               "The Maha drought result under the narrow rule rests on two seasons, Maha 2013/14 and Maha 2016/17 "
               "(8 district-seasons). The season rules (broad and narrow) are assumptions; flood flags are "
               "national.")


def stage_panel(data: dict, season: str, outcome: str):
    """Stage means (assumed windows): rho per index and stage, by period, for the chosen season and outcome."""
    st.markdown("#### Crop stages (assumed stage windows)")
    stg = data["stages"]
    if stg is None:
        missing_notice("Stage panel", "stages")
        return
    s = stg[(stg["season"] == season) & (stg["outcome"] == outcome)]
    period = st.segmented_control("Stage period", list(PERIODS), default="all", format_func=PERIODS.get,
                                  key="pv_stage_period") or "all"
    g = s[s["period"] == period]
    fig = go.Figure()
    for idx in [i for i in INDEX_ORDER if i in set(g["index"])]:
        r = g[g["index"] == idx].set_index("feature").reindex(list(STAGES))
        fig.add_trace(go.Bar(x=list(STAGES.values()), y=r["rho_pooled"], name=idx,
                             marker_color=theme.INDEX_COLOURS[idx.split("-")[0]],
                             marker_line=dict(color=theme.INK, width=[2 if p < ALPHA else 0 for p in r["p_block_perm"]]),
                             customdata=list(zip(r["p_block_perm"], r["n_pairs"])),
                             hovertemplate="%{x}: rho %{y:+.2f}, p %{customdata[0]:.4f}, n %{customdata[1]}"
                                           "<extra>" + idx + "</extra>"))
    fig.update_layout(title=f"{season}, {OUTCOMES[outcome].lower()}: rho by stage ({PERIODS[period].lower()})",
                      barmode="group")
    ui.show_chart(ui.style_fig(fig, 340, x_title="stage (assumed months)", y_title="Spearman rho (detrended)"),
                  "Dark outline: p < 0.05. Stage months are assumed (paddy_stages.py) and still to be checked "
                  "against a crop calendar.", key="pv_stage_chart")


def how_to_read(data: dict):
    """Assumptions, the 2018 break, the Mahaweli rows, the DCS source and the season definitions."""
    with st.expander("How to read this", icon=":material/help:"):
        st.markdown("\n".join(f"- {x}" for x in HOW_TO_READ))
        if data["results"] is not None:
            if st.toggle("Show the full results file (results.md)", key="pv_results_md"):
                st.markdown(data["results"])


def render_validation_evidence(base: Path | None = None):
    """The whole Validation evidence section, in one collapsed expander."""
    global BASE
    if base is not None:
        BASE = Path(base)
    with st.expander("Validation evidence: drought indices and DCS paddy outcomes", icon=":material/fact_check:"):
        data = load_all(BASE)
        if all(v is None for v in data.values()):
            st.info(f"No saved validation outputs in `{BASE}`. Run paddy_validation.py first.", icon=":material/info:")
            return
        headline(data)
        season, outcome, _ = results_table(data)
        scatter_viewer()
        event_table(data)
        stage_panel(data, season, outcome)
        how_to_read(data)
