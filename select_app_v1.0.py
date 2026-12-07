"""
select_app_v1.0.py  -  local Streamlit interface for the select v1.0 models (CO2 and H2 mixture uptakes of
IL/ZIF-8 composites, mixture selectivity estimated from the two predicted uptakes).
Run (in this folder):   streamlit run select_app_v1.0.py
Needs select_engine_v1.0.py, models/ (fill with select_models_v1.0.py) and the ilmof_ml_* csv files
(here, in data/, or in ml/select/).
"""
import os
import importlib.util
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("select_engine", os.path.join(HERE, "select_engine_v1.0.py"))
eng = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eng)

st.set_page_config(page_title="IL/ZIF-8 CO2/H2 selectivity", layout="wide")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.direction": "in", "ytick.direction": "in"})
TOP_N = 3
SHADES = [("#bbbbbb", "#000000"), ("#666666", "#ffffff"), ("#222222", "#ffffff")]
TP_LABEL = {(t, p): f"{t} K, {p:g} bar" for t, p in eng.TP}


@st.cache_resource(show_spinner="Loading models...")
def load(stamp):
    return eng.Engine()


@st.cache_data(show_spinner="Predicting all composites...")
def predict_all(stamp):
    return E.predict(E.mat)


stamp = tuple(os.path.getmtime(os.path.join(eng.MODEL_DIR, f)) for f in sorted(os.listdir(eng.MODEL_DIR)))
E = load(stamp)
ALL = predict_all(stamp)
CL = {c: eng.comp_label(c) for c in eng.COMPS}
ZIF8 = E.zif8_lookup()


def top_style(g, n=TOP_N):
    css = pd.DataFrame("", index=g.index, columns=g.columns)
    v = g.stack().dropna().sort_values(ascending=False).drop_duplicates().head(n)
    for i, val in enumerate(v.values):
        bg, fg = SHADES[min(i, len(SHADES) - 1)]
        css = css.mask(g == val, f"background-color: {bg}; color: {fg}" + ("; font-weight: bold" if i == 0 else ""))
    return css


def grid(d, col, fmt, top=True):
    """rows: T, P; columns: feed"""
    q = d.assign(cond=[TP_LABEL[(int(t), round(float(p), 3))] for t, p in zip(d.T_K, d.P_bar)])
    g = q.pivot_table(index="cond", columns="Composition", values=col).reindex(list(TP_LABEL.values()))
    g = g.rename(columns=CL)
    g.columns.name, g.index.name = "CO2/H2 feed", None
    sty = g.style.format(fmt, na_rep="")
    return sty.apply(lambda _: top_style(g), axis=None) if top else sty


# ============================== sidebar ==============================
st.sidebar.markdown("**Composite**")
mode = st.sidebar.radio("Input", ["From database", "Custom IL"], label_visibility="collapsed")
if mode == "From database":
    sets = st.sidebar.multiselect("Set", list(E.mat.set.unique()), list(E.mat.set.unique()),
                                  format_func=lambda s: eng.GROUPS.get(s, s))
    pool = E.mat[E.mat.set.isin(sets)]
    if pool.empty:
        st.stop()
    cat = st.sidebar.selectbox("Cation", sorted(pool.Cation.unique()))
    an = st.sidebar.selectbox("Anion", sorted(pool[pool.Cation == cat].Anion.unique()))
    il = pool[(pool.Cation == cat) & (pool.Anion == an)].sort_values("IL_loading_wt%")
    other = st.sidebar.checkbox("Other IL loading (not simulated)")
    if other:
        loading = st.sidebar.number_input("IL loading (wt%)", 1.0, 40.0, 20.0, 0.5)
        r0 = il.iloc[0]
        row = E.custom_row(f"[{cat}][{an}]", loading, r0.IL_MW_amu, r0.IL_HOMO_eV, r0.n_F, r0.n_hal).iloc[0]
        d = E.predict(pd.DataFrame([row]))
        setname = eng.GROUPS.get(r0["set"], r0["set"]) + ", loading not simulated (no GCMC)"
    else:
        lab = {r["Material ID"]: f"{r['IL_loading_wt%']:.1f}" for _, r in il.iterrows()}
        mid = st.sidebar.selectbox("IL loading (wt%)", list(lab), format_func=lab.get)
        row = il[il["Material ID"] == mid].iloc[0]
        d = ALL[ALL["Material ID"] == mid]
        loading, setname = row["IL_loading_wt%"], eng.GROUPS.get(row["set"], row["set"])
    title = f"[{cat}][{an}]/ZIF-8"
else:
    name = st.sidebar.text_input("IL name (label only)", "Custom IL")
    loading = st.sidebar.number_input("IL loading (wt%)", value=None, min_value=0.1, max_value=60.0, format="%.4g")
    mw = st.sidebar.number_input("IL molar mass (g/mol)", value=None, min_value=1.0, format="%.5g")
    homo = st.sidebar.number_input("HOMO energy of the isolated IL (eV)", value=None, max_value=0.0, format="%.4g",
                                   help="B3LYP-D2/6-311++G(d,p) ion pair, as in the paper")
    n_f = st.sidebar.number_input("F atoms per anion", 0, 20, 0)
    n_x = st.sidebar.number_input("Cl, Br and I atoms per anion", 0, 20, 0)
    if loading is None or mw is None or homo is None:
        st.write("Enter IL loading, IL molar mass and HOMO energy in the sidebar.")
        st.stop()
    row = E.custom_row(name, loading, mw, homo, n_f, n_f + n_x).iloc[0]
    d = E.predict(pd.DataFrame([row]))
    title, setname = f"{name}/ZIF-8", "Custom IL"

# ============================== header ==============================
st.markdown(f"### {title}, {loading:.1f} wt%")
notes = [setname]
flags = E.out_of_range(row)
if flags:
    notes.append("outside the library range: " + ", ".join(f"{c} {v:.3g} ({lo:.3g} to {hi:.3g})" for c, v, lo, hi in flags))
st.caption(" · ".join(notes))

tab1, tab2, tab3 = st.tabs(["Composite", "Ranking", "Models"])

# ============================== composite ==============================
with tab1:
    has_sim = d.S_sim.notna().any()
    c1, c2 = st.columns(2)
    c1.markdown("Estimated S$_{mix}$ (from predicted uptakes)")
    c1.table(grid(d, "S_ml", "{:.0f}"))
    if has_sim:
        c2.markdown("S$_{mix}$, GCMC")
        c2.table(grid(d, "S_sim", "{:.0f}"))
    c1, c2 = st.columns(2)
    c1.markdown("N$_{CO_2}$ (mol/kg), predicted")
    c1.table(grid(d, "N_CO2_ml", "{:.3g}", top=False))
    c2.markdown("N$_{H_2}$ (mol/kg), predicted")
    c2.table(grid(d, "N_H2_ml", "{:.3g}", top=False))
    if has_sim:
        c1, c2 = st.columns(2)
        c1.markdown("N$_{CO_2}$ (mol/kg), GCMC")
        c1.table(grid(d, "N_CO2_sim", "{:.3g}", top=False))
        c2.markdown("N$_{H_2}$ (mol/kg), GCMC")
        c2.table(grid(d, "N_H2_sim", "{:.3g}", top=False))

    tp = st.selectbox("Condition", eng.TP, format_func=lambda k: TP_LABEL[k], index=1)
    q = d[(d.T_K == tp[0]) & ((d.P_bar - tp[1]).abs() < 1e-6)].sort_values("y_CO2")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(q.y_CO2, q.S_ml, "o-", color="black", ms=10, lw=1.6, label="Estimated")
    if q.S_sim.notna().any():
        ax.plot(q.y_CO2, q.S_sim, "s", mfc="none", color="black", ms=12, mew=1.8, label="GCMC")
    z = [ZIF8.get((c, tp[0], round(tp[1], 3))) for c in q.Composition]
    if any(v is not None for v in z):
        ax.plot(q.y_CO2, z, "--", color="grey", lw=1.6, label="ZIF-8")
    ax.set_xlabel("CO$_2$ mole fraction in feed")
    ax.set_ylabel("S$_{mix}$ (CO$_2$/H$_2$)")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=13)
    st.pyplot(fig, width="content")

# ============================== ranking ==============================
with tab2:
    c1, c2, c3, c4 = st.columns(4)
    comp2 = c1.selectbox("CO2/H2 feed", ["All"] + eng.COMPS, index=2, format_func=lambda c: CL.get(c, c), key="r_c")
    tp2 = c2.selectbox("Condition", eng.TP, index=1, format_func=lambda k: TP_LABEL[k], key="r_tp")
    src = c3.selectbox("Rank by", ["Estimated S", "GCMC S"], key="r_s")
    n = c4.number_input("Rows", 5, 500, 20, 5)
    lsets = st.multiselect("Set", list(E.mat.set.unique()), list(E.mat.set.unique()),
                           format_func=lambda s: eng.GROUPS.get(s, s), key="r_set")
    col = "S_ml" if src.startswith("Est") else "S_sim"
    Q = ALL[ALL.set.isin(lsets) & (ALL.T_K == tp2[0]) & ((ALL.P_bar - tp2[1]).abs() < 1e-6)]
    if comp2 != "All":
        Q = Q[Q.Composition == comp2]
    Q = Q.dropna(subset=[col])
    Q = Q.sort_values(col, ascending=False).head(int(n))
    out = pd.DataFrame({"IL": ("[" + Q.Cation + "][" + Q.Anion + "]").values, "Loading (wt%)": Q["IL_loading_wt%"].values,
                        "Feed": Q.Composition.map(CL).values,
                        "Set": Q.set.map(lambda s: eng.GROUPS.get(s, s)).values,
                        "S estimated": Q.S_ml.values, "S GCMC": Q.S_sim.values,
                        "N_CO2 predicted": Q.N_CO2_ml.values, "N_H2 predicted": Q.N_H2_ml.values})
    if comp2 != "All":
        out = out.drop(columns="Feed")
    out.index = range(1, len(out) + 1)
    st.dataframe(out.style.format({"Loading (wt%)": "{:.1f}", "S estimated": "{:.0f}", "S GCMC": "{:.0f}",
                                   "N_CO2 predicted": "{:.3g}", "N_H2 predicted": "{:.3g}"}, na_rep=""),
                 height=min(700, 38 + 35 * len(out)))
    st.download_button("Download CSV", out.to_csv(index_label="Rank"), "ranking.csv")

# ============================== models ==============================
with tab3:
    st.table(pd.DataFrame([{"Gas": g, "Target": e["target"], "Inputs": ", ".join(e["features"]), "Source": e["source"]}
                           for g, e in E.manifest["models"].items()]))
    st.table(pd.DataFrame([(c, f"{lo:.4g}", f"{hi:.4g}") for c, (lo, hi) in E.ranges.items()],
                          columns=["Input", "Library min", "Library max"]).set_index("Input"))
    st.caption("S_mix = (N_CO2/N_H2)/(y_CO2/y_H2), estimated from the two predicted uptakes. "
               "Halogen content (mmol/g composite) and F mass fraction of the IL are computed from the loading, "
               "the IL molar mass and the halogen atoms of the anion. Predictions are most reliable for anions "
               "of known chemistry; new anion chemistries carry larger errors.")