"""
select_engine_v1.0.py  -  model engine for the select v1.0 Streamlit app (no Streamlit inside, importable anywhere).

Loads the two uptake models (models/ + manifest.json, written by select_models_v1.0.py), builds the five IL features
exactly as select_v1.0_train.py does, predicts log10 N_CO2 and log10 N_H2 and estimates
    S_mix = (N_CO2 / N_H2) / (y_CO2 / (1 - y_CO2))
GCMC uptakes (library and 729 uptake tables) are attached where they exist, for comparison only.
Data files are searched in DATA_DIRS (first hit wins).
"""
import os
import json
import numpy as np
import pandas as pd
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
DATA_DIRS = [HERE, os.path.join(HERE, "data"), os.path.join(HERE, "..", "..", "select")]   # local copy, data/, ml/select/
MAT_FILES = {"library": "ilmof_ml_v1.3_materials.csv", "unseen": "ilmof_ml_729_materials.csv"}
UPTAKE_FILES = {"library": "ilmof_ml_v1.3_uptake_long.csv", "unseen": "ilmof_ml_729_uptake_long.csv"}

# conditions offered in the app: the process conditions of the paper (20 bar was training-only)
COMPS = ["0397", "1585", "4060", "5050", "7030", "8515", "9010"]
TP = [(298, 0.1), (298, 1.0), (298, 10.0), (373, 0.1), (373, 1.0)]

# anion halogen counts (F, Cl, Br, I), same table as select_v1.0_train.py (ANION_ATOMS, halogen columns only)
ANION_HAL = {
    "Ac": (0, 0, 0, 0), "Ala": (0, 0, 0, 0), "AsF6": (6, 0, 0, 0), "BCF6": (6, 0, 0, 0), "BCl4": (0, 4, 0, 0),
    "BClF3": (3, 1, 0, 0), "BF4": (4, 0, 0, 0), "Br": (0, 0, 1, 0), "CCN3": (0, 0, 0, 0), "CF3SO3": (3, 0, 0, 0),
    "Cl": (0, 1, 0, 0), "ClO4": (0, 1, 0, 0), "DCA": (0, 0, 0, 0), "DHP": (0, 0, 0, 0), "DMP": (0, 0, 0, 0),
    "EtSO4": (0, 0, 0, 0), "For": (0, 0, 0, 0), "Gly": (0, 0, 0, 0), "HA": (0, 0, 0, 0), "HC": (0, 0, 0, 0),
    "HSO4": (0, 0, 0, 0), "I": (0, 0, 0, 1), "Lac": (0, 0, 0, 0), "MC": (0, 0, 0, 0), "MeSO3": (0, 0, 0, 0),
    "MeSO4": (0, 0, 0, 0), "NO3": (0, 0, 0, 0), "PF6": (6, 0, 0, 0), "Phosp": (0, 0, 0, 0), "SCN": (0, 0, 0, 0),
    "SbF6": (6, 0, 0, 0), "Ser": (0, 0, 0, 0), "Sulf": (0, 0, 0, 0), "TFA": (3, 0, 0, 0), "Tf2N": (6, 0, 0, 0),
    "BCN4": (0, 0, 0, 0), "DEP": (0, 0, 0, 0), "FSI": (2, 0, 0, 0), "Tos": (0, 0, 0, 0), "Tz": (0, 0, 0, 0),
}
F_MASS = 18.998
GROUPS = {"library": "Library", "new_cation": "New cation", "new_anion": "New anion",
          "both_new": "New cation and anion", "cross_class": "Non-imidazolium cation"}


def _find(name):
    for d in DATA_DIRS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None


def comp_label(c):
    return f"{c[:2]}/{c[2:]}"


def il_features(loading_wt, mw, homo, n_f, n_hal):
    """the five IL inputs, same formulas as build_materials() in select_v1.0_train.py"""
    w = np.asarray(loading_wt, float) / 100
    mw = np.asarray(mw, float)
    return {"IL_loading_wt%": np.asarray(loading_wt, float), "IL_MW_amu": mw,
            "hal_mmol_g": 1000 * w * np.asarray(n_hal, float) / mw,
            "wF_IL": np.asarray(n_f, float) * F_MASS / mw, "IL_HOMO_eV": np.asarray(homo, float)}


class Engine:
    def __init__(self):
        self.manifest = json.load(open(os.path.join(MODEL_DIR, "manifest.json")))
        self.models, self.features = {}, {}
        for gas, e in self.manifest["models"].items():
            self.models[gas] = joblib.load(os.path.join(MODEL_DIR, e["file"]))
            self.features[gas] = e["features"]
        self.mat = self._materials()
        self.ranges = self._ranges()
        self.gcmc = self._gcmc()

    # ---------------- data ----------------
    def _materials(self):
        out = []
        for setname, f in MAT_FILES.items():
            p = _find(f)
            if p is None:
                continue
            m = pd.read_csv(p)
            m = m[m.Cation != "none"].copy()
            m["set"] = m["Group"] if "Group" in m else "library"
            hal = m.Anion.map(lambda a: ANION_HAL.get(a, (np.nan,) * 4))
            m["n_F"] = [h[0] for h in hal]
            m["n_hal"] = [sum(h) for h in hal]
            out.append(m[["Material ID", "Cation", "Anion", "IL", "Nominal_wt", "IL_loading_wt%", "IL_MW_amu",
                          "IL_HOMO_eV", "n_F", "n_hal", "set"]])
        mat = pd.concat(out, ignore_index=True)
        mat = mat.dropna(subset=["IL_HOMO_eV", "n_F"])
        for k, v in il_features(mat["IL_loading_wt%"], mat.IL_MW_amu, mat.IL_HOMO_eV, mat.n_F, mat.n_hal).items():
            mat[k] = v
        return mat

    def _ranges(self):
        lib = self.mat[self.mat.set == "library"]
        cols = ["IL_loading_wt%", "IL_MW_amu", "hal_mmol_g", "wF_IL", "IL_HOMO_eV"]
        r = {c: (lib[c].min(), lib[c].max()) for c in cols}
        r.update({"y_CO2": (0.03, 0.90), "T_K": (298, 373), "P_bar": (0.1, 20.0)})
        return r

    def _gcmc(self):
        out = []
        for f in UPTAKE_FILES.values():
            p = _find(f)
            if p is None:
                continue
            u = pd.read_csv(p, dtype={"Composition": str})
            keep = ["Material ID", "Composition", "T_K", "P_bar", "N_CO2", "N_H2"] + \
                   [c for c in ("ZIF8_N_CO2", "ZIF8_N_H2") if c in u]
            out.append(u[keep])
        if not out:
            return None
        g = pd.concat(out, ignore_index=True)
        g["P_bar"] = g.P_bar.astype(float).round(3)
        return g

    # ---------------- prediction ----------------
    def conditions(self):
        return pd.DataFrame([{"Composition": c, "y_CO2": int(c[:2]) / 100, "T_K": t, "P_bar": p}
                             for c in COMPS for t, p in TP])

    def predict(self, rows):
        """rows: one row per material with the five IL features; returns rows x conditions with N and S"""
        d = rows.merge(self.conditions(), how="cross")
        for gas in ("CO2", "H2"):
            d[f"N_{gas}_ml"] = 10 ** self.models[gas].predict(d[self.features[gas]].values.astype(float))
        y = d.y_CO2
        d["S_ml"] = (d.N_CO2_ml / d.N_H2_ml) / (y / (1 - y))
        return self.with_gcmc(d)

    def with_gcmc(self, d):
        for c in ("N_CO2_sim", "N_H2_sim", "S_sim", "S_ZIF8"):
            d[c] = np.nan
        if self.gcmc is None or "Material ID" not in d:
            return d
        g = self.gcmc
        k = ["Material ID", "Composition", "T_K", "P_bar"]
        d = d.drop(columns=["N_CO2_sim", "N_H2_sim", "S_sim", "S_ZIF8"]).assign(P_bar=d.P_bar.round(3))
        d = d.merge(g.rename(columns={"N_CO2": "N_CO2_sim", "N_H2": "N_H2_sim"}), on=k, how="left")
        y = d.y_CO2
        d["S_sim"] = (d.N_CO2_sim / d.N_H2_sim) / (y / (1 - y))
        if "ZIF8_N_CO2" in d:
            d["S_ZIF8"] = (d.ZIF8_N_CO2 / d.ZIF8_N_H2) / (y / (1 - y))
            z = d.groupby(["Composition", "T_K", "P_bar"]).S_ZIF8.transform("first")
            d["S_ZIF8"] = d.S_ZIF8.fillna(z)
        return d

    def zif8_lookup(self):
        """pristine ZIF-8 selectivity per condition (from the uptake tables)"""
        if self.gcmc is None or "ZIF8_N_CO2" not in self.gcmc:
            return {}
        z = self.gcmc.dropna(subset=["ZIF8_N_CO2"]).groupby(["Composition", "T_K", "P_bar"])[
            ["ZIF8_N_CO2", "ZIF8_N_H2"]].first().reset_index()
        z["S"] = (z.ZIF8_N_CO2 / z.ZIF8_N_H2) / ((z.Composition.str[:2].astype(int) / 100) /
                                                (1 - z.Composition.str[:2].astype(int) / 100))
        return {(r.Composition, int(r.T_K), round(float(r.P_bar), 3)): r.S for r in z.itertuples()}

    def custom_row(self, name, loading, mw, homo, n_f, n_hal):
        f = il_features([loading], [mw], [homo], [n_f], [n_hal])
        r = {k: v[0] for k, v in f.items()}
        r.update({"Material ID": f"custom:{name}", "IL": name, "set": "custom"})
        return pd.DataFrame([r])

    def out_of_range(self, row):
        """inputs outside the library range (IL features) -> list of (name, value, lo, hi)"""
        out = []
        for c in ("IL_loading_wt%", "IL_MW_amu", "hal_mmol_g", "wF_IL", "IL_HOMO_eV"):
            lo, hi = self.ranges[c]
            v = float(row[c])
            if v < lo - 1e-9 or v > hi + 1e-9:
                out.append((c, v, lo, hi))
        return out
