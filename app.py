# app.py -- Prédictions-Foot complet avec coupon IA automatique (optimisé batch)
import os
import io
import csv
import json
import pickle
import hashlib
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from catboost import CatBoostClassifier
from scipy.stats import poisson
import streamlit as st
import matplotlib.pyplot as plt

# -------------------------------------------------------------
#  CONFIG GÉNÉRALE
# -------------------------------------------------------------
st.set_page_config(
    page_title="Prédictions-Foot",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .dataframe tbody tr td { padding: 6px 8px; }
    .dataframe thead tr th { padding: 6px 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------------------------------------------
#  PARAMÈTRES GÉNÉRAUX
# -------------------------------------------------------------
API_KEY = (
    st.secrets.get("FOOTBALL_DATA_API_KEY")
    if hasattr(st, "secrets") else None
) or os.getenv("FOOTBALL_DATA_API_KEY")

if not API_KEY:
    st.error("⚠️ Clé API manquante. Configure FOOTBALL_DATA_API_KEY via st.secrets ou variable d’environnement.")
    st.stop()

URL_BASE = "https://api.football-data.org/v4/"
HEADERS = {"X-Auth-Token": API_KEY}

competitions = {
    "PL": "Premier League (Angleterre)",
    "PD": "La Liga (Espagne)",
    "SA": "Serie A (Italie)",
    "BL1": "Bundesliga (Allemagne)",
    "FL1": "Ligue 1 (France)",
    "PPL": "Liga Portugal Betclic",
    "CL": "UEFA Champions League"   # ✅ ajouté
}

# Répertoire pour persister modèles
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------------------------------------
#  HELPERS API + FEATURES
# -------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_matches(competition_code: str, season: int, _api_key=API_KEY) -> pd.DataFrame:
    # _api_key dans signature => invalide le cache si la clé change
    url = f"{URL_BASE}competitions/{competition_code}/matches?season={season}"
    try:
        r = requests.get(url, headers={"X-Auth-Token": _api_key}, timeout=120)
    except Exception as e:
        st.warning(f"API error saison {season}: {e}")
        return pd.DataFrame()
    if r.status_code != 200:
        st.warning(f"API {r.status_code} saison {season}: {r.text}")
        return pd.DataFrame()

    items = r.json().get("matches", [])
    if not items:
        return pd.DataFrame()

    df = pd.json_normalize(items)
    required_cols = [
        "utcDate",
        "homeTeam.name",
        "awayTeam.name",
        "score.fullTime.home",
        "score.fullTime.away",
        "status",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.warning(f"Colonnes manquantes dans la réponse API: {missing}")
        return pd.DataFrame()

    df = df[required_cols].rename(
        columns={
            "utcDate": "utcDate",
            "homeTeam.name": "home",
            "awayTeam.name": "away",
            "score.fullTime.home": "buts_domicile",
            "score.fullTime.away": "buts_exterieur",
            "status": "status",
        }
    )
    df["utcDate"] = pd.to_datetime(df["utcDate"], utc=True, errors="coerce")
    df["buts_domicile"] = pd.to_numeric(df["buts_domicile"], errors="coerce")
    df["buts_exterieur"] = pd.to_numeric(df["buts_exterieur"], errors="coerce")
    df = df.dropna(subset=["utcDate"]).sort_values("utcDate").reset_index(drop=True)
    return df

# ✅ Nouvelle fonction Ligue des Champions aujourd’hui (liste brute des matchs du jour)
@st.cache_data(show_spinner=False)
def fetch_champions_league_today(_api_key=API_KEY):
    today = datetime.now(timezone.utc).date()
    url = f"{URL_BASE}competitions/CL/matches"
    try:
        r = requests.get(url, headers={"X-Auth-Token": _api_key}, timeout=60)
        if r.status_code != 200:
            return pd.DataFrame()
        matches = r.json().get("matches", [])
    except Exception:
        return pd.DataFrame()

    df = pd.json_normalize(matches)
    if df.empty or "utcDate" not in df.columns:
        return pd.DataFrame()

    df["utcDate"] = pd.to_datetime(df["utcDate"], utc=True, errors="coerce")
    df["date_only"] = df["utcDate"].dt.date
    df = df[df["date_only"] == today]

    return df[["utcDate","homeTeam.name","awayTeam.name","status"]].rename(
        columns={
            "homeTeam.name":"home",
            "awayTeam.name":"away",
            "status":"status"
        }
    )

def build_team_match_rows(df_matches: pd.DataFrame) -> pd.DataFrame:
    if df_matches.empty:
        return pd.DataFrame(
            columns=[
                "match_id","team","opponent","is_home","goals_for","goals_against","utcDate","played","result_team",
            ]
        )

    rows = []
    for idx, r in df_matches.iterrows():
        rows.append(
            {
                "match_id": idx,
                "team": r["home"],
                "opponent": r["away"],
                "is_home": 1,
                "goals_for": int(r["buts_domicile"]) if pd.notnull(r["buts_domicile"]) else 0,
                "goals_against": int(r["buts_exterieur"]) if pd.notnull(r["buts_exterieur"]) else 0,
                "utcDate": r["utcDate"],
                "played": bool(pd.notnull(r["buts_domicile"]))
            }
        )
        rows.append(
            {
                "match_id": idx,
                "team": r["away"],
                "opponent": r["home"],
                "is_home": 0,
                "goals_for": int(r["buts_exterieur"]) if pd.notnull(r["buts_exterieur"]) else 0,
                "goals_against": int(r["buts_domicile"]) if pd.notnull(r["buts_domicile"]) else 0,
                "utcDate": r["utcDate"],
                "played": bool(pd.notnull(r["buts_domicile"]))
            }
        )
    df_tm = pd.DataFrame(rows).sort_values(["team","utcDate"]).reset_index(drop=True)
    df_tm["result_team"] = np.sign(df_tm["goals_for"] - df_tm["goals_against"]).astype(int)
    return df_tm

def add_rolling_stats(df_tm: pd.DataFrame, windows=(3,5,10)) -> pd.DataFrame:
    if df_tm.empty:
        return df_tm
    df_tm = df_tm.copy()

    mask_played = df_tm["played"].astype(bool)
    for col in ["goals_for","goals_against","result_team"]:
        df_tm[f"{col}_played"] = df_tm[col].where(mask_played)

    for w in windows:
        prefix = f"last{w}_"
        df_tm[f"{prefix}gf"] = (
            df_tm.groupby("team")["goals_for_played"].transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )
        df_tm[f"{prefix}ga"] = (
            df_tm.groupby("team")["goals_against_played"].transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )
        # IMPORTANT : winrate uniquement sur matchs joués
        df_tm[f"{prefix}winrate"] = (
            df_tm.groupby("team")["result_team_played"].transform(lambda x: (x.shift(1) == 1).rolling(w, min_periods=1).mean())
        )
        # Splits home/away
        s_home_gf = (
            df_tm.groupby("team")[['goals_for_played','is_home']]
            .apply(lambda g: g['goals_for_played'].where(g['is_home']==1).shift(1).rolling(w, min_periods=1).mean())
            .reset_index(level=0, drop=True)
        )
        df_tm[f"{prefix}gf_home"] = s_home_gf
        s_away_gf = (
            df_tm.groupby("team")[['goals_for_played','is_home']]
            .apply(lambda g: g['goals_for_played'].where(g['is_home']==0).shift(1).rolling(w, min_periods=1).mean())
            .reset_index(level=0, drop=True)
        )
        df_tm[f"{prefix}gf_away"] = s_away_gf
        s_home_ga = (
            df_tm.groupby("team")[['goals_against_played','is_home']]
            .apply(lambda g: g['goals_against_played'].where(g['is_home']==1).shift(1).rolling(w, min_periods=1).mean())
            .reset_index(level=0, drop=True)
        )
        df_tm[f"{prefix}ga_home"] = s_home_ga
        s_away_ga = (
            df_tm.groupby("team")[['goals_against_played','is_home']]
            .apply(lambda g: g['goals_against_played'].where(g['is_home']==0).shift(1).rolling(w, min_periods=1).mean())
            .reset_index(level=0, drop=True)
        )
        df_tm[f"{prefix}ga_away"] = s_away_ga

    df_tm.drop(columns=[c for c in df_tm.columns if c.endswith("_played")], inplace=True, errors="ignore")
    return df_tm

def compute_home_multiplier(df_tm: pd.DataFrame) -> float:
    if df_tm.empty:
        return 1.02
    mask_played = df_tm["played"] == True
    home_goals = df_tm[(df_tm["is_home"]==1) & (mask_played)]["goals_for"].sum()
    away_goals = df_tm[(df_tm["is_home"]==0) & (mask_played)]["goals_for"].sum()
    total = home_goals + away_goals
    if total == 0:
        return 1.02
    mult = 1.0 + ((home_goals / total) - 0.5)
    return float(np.clip(mult, 0.90, 1.10))

def _safe_team_row_for_match(df_tm: pd.DataFrame, team: str, match_idx: int) -> pd.Series:
    cols = df_tm.columns
    m = df_tm[(df_tm["team"] == team) & (df_tm["match_id"] == match_idx)]
    if not m.empty:
        return m.iloc[0]
    m2 = df_tm[(df_tm["team"] == team) & (df_tm["match_id"] <= match_idx)]
    if not m2.empty:
        return m2.iloc[-1]
    neutral = {c: 0 for c in cols}
    neutral.update({"team": team, "match_id": match_idx, "is_home": 1, "played": False})
    return pd.Series(neutral)

def extract_features_for_match(row, df_tm):
    match_idx = row.name
    home = row["home"]
    away = row["away"]

    home_row = _safe_team_row_for_match(df_tm, home, match_idx)
    away_row = _safe_team_row_for_match(df_tm, away, match_idx)

    features = {}
    for w in (3,5,10):
        for side, tm_row in [("home", home_row), ("away", away_row)]:
            for stat in [
                f"last{w}_gf", f"last{w}_ga", f"last{w}_winrate",
                f"last{w}_gf_home", f"last{w}_gf_away", f"last{w}_ga_home", f"last{w}_ga_away",
            ]:
                val = tm_row.get(stat, np.nan)
                features[f"{side}_{stat}"] = float(val) if pd.notnull(val) else 0.0

    features["form_diff5"] = (features["home_last5_gf"] - features["home_last5_ga"]) - (features["away_last5_gf"] - features["away_last5_ga"])
    features["winrate_diff5"] = features["home_last5_winrate"] - features["away_last5_winrate"]
    return pd.Series(features)

# --------------------
# Poisson utils
# --------------------
def poisson_probs(lambda_home, lambda_away, max_goals=7):
    max_goals = int(max(1, max_goals))
    mat = np.zeros((max_goals+1, max_goals+1), dtype=float)
    for i in range(max_goals+1):
        for j in range(max_goals+1):
            mat[i,j] = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)
    return {
        "home_win": float(np.triu(mat, 1).sum()),
        "draw": float(np.trace(mat)),
        "away_win": float(np.tril(mat, -1).sum()),
        "matrix": mat,
    }

def top_correct_scores(score_matrix: np.ndarray, k=3):
    if score_matrix.size == 0:
        return []
    flat = score_matrix.flatten()
    k = int(max(1, min(k, flat.size)))
    idx = np.argpartition(-flat, range(k))[:k]
    pairs = [(int(i // score_matrix.shape[1]), int(i % score_matrix.shape[1]), float(flat[i])) for i in idx]
    pairs.sort(key=lambda x: -x[2])
    return pairs

def market_lines_from_matrix(mat: np.ndarray):
    out = {}
    if mat.size == 0:
        return out
    gmax = mat.shape[0] - 1
    total_probs = {}
    for t in range(0, 2*gmax + 1):
        total_probs[t] = float(np.sum([mat[i, j] for i in range(gmax+1) for j in range(gmax+1) if i + j == t]))

    def over_under(k):
        under = sum(v for g, v in total_probs.items() if g <= k)
        over = 1 - under
        return under, over

    for line in [0.5, 1.5, 2.5, 3.5]:
        k = int(np.floor(line))
        u, o = over_under(k)
        out[f"Under {line}"] = float(u)
        out[f"Over {line}"] = float(o)

    btts_yes = 1 - (float(np.sum(mat[0, :])) + float(np.sum(mat[:, 0])) - float(mat[0, 0]))
    out["BTTS Yes"] = float(btts_yes)
    out["BTTS No"] = float(1 - btts_yes)
    out["top_scores"] = [(f"{h}-{a}", float(p)) for h, a, p in top_correct_scores(mat, k=3)]
    return out

# -------------------------------------------------------------
#  CALIBRATION (optionnelle)
# -------------------------------------------------------------
try:
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

class MultiIsotonic:
    def __init__(self, classes=("home_win","draw","away_win")):
        self.classes = list(classes)
        self.models = {c: None for c in self.classes}
        self.fitted = False

    def fit(self, proba_df: pd.DataFrame, y: pd.Series):
        if not SKLEARN_OK:
            return
        for c in self.classes:
            y_bin = (y == c).astype(int).values
            x = proba_df[c].values
            if np.unique(x).size < 3 or y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
                self.models[c] = None
                continue
            iso = IsotonicRegression(out_of_bounds='clip')
            iso.fit(x, y_bin)
            self.models[c] = iso
        self.fitted = True

    def transform(self, proba_row: dict) -> dict:
        if not SKLEARN_OK or not self.fitted:
            return proba_row
        out = {}
        for c in self.classes:
            m = self.models.get(c)
            p = proba_row.get(c, 0.0)
            if m is None:
                out[c] = p
            else:
                out[c] = float(m.transform([p])[0])
        s = sum(out.values()) or 1.0
        return {k: v/s for k, v in out.items()}

class MultiPlatt:
    """Calibration Platt multiclasses via OvR logistic."""
    def __init__(self, classes=("home_win","draw","away_win")):
        self.classes = list(classes)
        self.models = {c: None for c in self.classes}
        self.fitted = False

    def fit(self, proba_df: pd.DataFrame, y: pd.Series):
        if not SKLEARN_OK:
            return
        for c in self.classes:
            y_bin = (y == c).astype(int).values
            X = proba_df[self.classes].values
            if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
                self.models[c] = None
                continue
            lr = LogisticRegression(max_iter=200)
            lr.fit(X, y_bin)
            self.models[c] = lr
        self.fitted = True

    def transform(self, proba_row: dict) -> dict:
        if not SKLEARN_OK or not self.fitted:
            return proba_row
        x = np.array([[proba_row.get(c, 0.0) for c in self.classes]])
        out = {}
        for i, c in enumerate(self.classes):
            m = self.models.get(c)
            if m is None:
                out[c] = proba_row.get(c, 0.0)
            else:
                out[c] = float(m.predict_proba(x)[0,1])
        s = sum(out.values()) or 1.0
        return {k: v/s for k, v in out.items()}

class HybridCalibrator:
    """Utilise Isotonic si dispo; sinon Platt; sinon passthrough."""
    def __init__(self):
        self.iso = MultiIsotonic()
        self.platt = MultiPlatt()
        self.which = "none"

    def fit(self, proba_df: pd.DataFrame, y: pd.Series):
        if SKLEARN_OK:
            try:
                self.iso.fit(proba_df, y)
                if self.iso.fitted and any(m is not None for m in self.iso.models.values()):
                    self.which = "isotonic"
                    return
            except Exception:
                pass
            try:
                self.platt.fit(proba_df, y)
                if self.platt.fitted and any(m is not None for m in self.platt.models.values()):
                    self.which = "platt"
                    return
            except Exception:
                pass
        self.which = "none"

    def transform(self, proba_row: dict) -> dict:
        if self.which == "isotonic":
            return self.iso.transform(proba_row)
        if self.which == "platt":
            return self.platt.transform(proba_row)
        return proba_row

# -------------------------------------------------------------
#  VALUE + KELLY
# -------------------------------------------------------------
def implied_probs_from_odds(odds: dict):
    inv = {k: (1.0/v if v and v>1 else np.nan) for k,v in odds.items()}
    ov = np.nansum(list(inv.values()))
    if ov <= 0 or not np.isfinite(ov):
        return {k: np.nan for k in odds}
    return {k: inv[k]/ov for k in odds}

def value_ev(prob_model: float, odd_raw: float):
    # EV simple sur stake=1
    return prob_model * odd_raw - 1.0

def kelly_fraction(prob: float, odd: float, fraction=0.25):
    b = odd - 1.0
    if b <= 0:
        return 0.0
    k = (b*prob - (1.0 - prob)) / b
    return max(0.0, k) * fraction

def stake(bankroll: float, prob: float, odd: float, cap=0.03, fraction=0.25):
    f = kelly_fraction(prob, odd, fraction=fraction)
    f = min(f, cap)
    return round(bankroll * f, 2)

def select_bets(rows, bankroll, min_edge=0.02, max_picks=5, kelly_frac=0.25, stake_cap=0.03, min_prob=0.55):
    candidates = []
    for r in rows:
        for k in ["home_win","draw","away_win"]:
            p = r["probs"][k]
            odd = r["odds"][{"home_win":"H","draw":"D","away_win":"A"}[k]] if r.get("odds") else None
            if not odd or odd <= 1:
                continue
            ev = value_ev(p, odd)
            fair_p = 1.0/odd
            edge = p - fair_p
            if ev > 0 and edge >= min_edge and p >= min_prob:
                stak = stake(bankroll, p, odd, cap=stake_cap, fraction=kelly_frac)
                candidates.append({
                    "utc": r["utc"],
                    "home": r["home"],
                    "away": r["away"],
                    "pick": k,
                    "prob": round(p,4),
                    "odd": odd,
                    "ev": round(ev,4),
                    "edge": round(edge,4),
                    "stake": stak,
                })
    candidates.sort(key=lambda x: (x["edge"], x["ev"]), reverse=True)
    return candidates[:max_picks]

# -------------------------------------------------------------
#  PRÉDICTION MATCH (single + batch)
# -------------------------------------------------------------
def predict_match(home_team: str, away_team: str, match_idx: int, max_goals_local: int, pois_w: float) -> dict:
    # Ces variables globales existent plus loin; on ne les lit pas ici, on reçoit l'essentiel en paramètres
    home_row = _safe_team_row_for_match(df_tm, home_team, match_idx)
    away_row = _safe_team_row_for_match(df_tm, away_team, match_idx)

    features = {}
    for col in feature_columns:
        if col.startswith("home_"):
            key = col.replace("home_", "")
            val = home_row.get(key, np.nan)
            features[col] = float(val) if pd.notnull(val) else 0.0
        elif col.startswith("away_"):
            key = col.replace("away_", "")
            val = away_row.get(key, np.nan)
            features[col] = float(val) if pd.notnull(val) else 0.0
        else:
            base = df_full.loc[match_idx, col] if col in df_full.columns else 0.0
            features[col] = float(base) if pd.notnull(base) else 0.0

    X_live = pd.DataFrame([features])[feature_columns].fillna(0)
    try:
        proba = cb_clf.predict_proba(X_live)[0]
        probs_ml = dict(zip(cb_clf.classes_, proba))
        probs_ml = {k: float(probs_ml.get(k, 0.0)) for k in ["home_win","draw","away_win"]}
    except Exception:
        probs_ml = {"home_win": 0.33, "draw": 0.34, "away_win": 0.33}

    # Calibration
    try:
        if calibrator and getattr(calibrator, "which", "none") != "none":
            probs_ml = calibrator.transform(probs_ml)
    except Exception:
        pass

    # paramètres Poisson via forme 5 derniers + avantage domicile
    gf_h = float(home_row.get("last5_gf", 1.2)) if pd.notnull(home_row.get("last5_gf", np.nan)) else 1.2
    ga_h = float(home_row.get("last5_ga", 1.2)) if pd.notnull(home_row.get("last5_ga", np.nan)) else 1.2
    gf_a = float(away_row.get("last5_gf", 1.2)) if pd.notnull(away_row.get("last5_gf", np.nan)) else 1.2
    ga_a = float(away_row.get("last5_ga", 1.2)) if pd.notnull(away_row.get("last5_ga", np.nan)) else 1.2

    lam_home = max(0.2, ((gf_h + ga_a) / 2.0) * home_multiplier)
    lam_away = max(0.2, ((gf_a + ga_h) / 2.0))

    pois = poisson_probs(lam_home, lam_away, max_goals=max_goals_local)

    final = {k: (1.0 - pois_w) * probs_ml[k] + pois_w * float(pois[k]) for k in ["home_win","draw","away_win"]}
    s = sum(final.values()) or 1.0
    final = {k: v/s for k, v in final.items()}

    final["1X"] = final["home_win"] + final["draw"]
    final["X2"] = final["away_win"] + final["draw"]
    final["12"] = final["home_win"] + final["away_win"]

    final["lambda_home"] = float(lam_home)
    final["lambda_away"] = float(lam_away)
    final["exp_goals_match"] = float(lam_home + lam_away)

    mat = pois["matrix"]
    lines = market_lines_from_matrix(mat)
    final.update(lines)
    final["matrix"] = mat

    return final

def predict_matches_batch(matches_df: pd.DataFrame, df_tm: pd.DataFrame, df_full: pd.DataFrame,
                          feature_columns, cb_clf, calibrator, max_goals=7, pois_w=0.3):
    """
    Prédire plusieurs matchs en une seule fois (optimisé).
    matches_df doit contenir: home, away, match_idx (et idéalement 'utc' pour l'affichage)
    Retourne dict[match_idx] -> dict résultats
    """
    if matches_df.empty:
        return {}

    # Construire features pour tous les matchs
    feature_rows = []
    rows_info = []  # garde (match_idx, home_team, away_team)
    for _, row in matches_df.iterrows():
        home_team, away_team, match_idx = row["home"], row["away"], int(row["match_idx"])

        home_row = _safe_team_row_for_match(df_tm, home_team, match_idx)
        away_row = _safe_team_row_for_match(df_tm, away_team, match_idx)

        features = {}
        for col in feature_columns:
            if col.startswith("home_"):
                key = col.replace("home_", "")
                val = home_row.get(key, np.nan)
                features[col] = float(val) if pd.notnull(val) else 0.0
            elif col.startswith("away_"):
                key = col.replace("away_", "")
                val = away_row.get(key, np.nan)
                features[col] = float(val) if pd.notnull(val) else 0.0
            else:
                base = df_full.loc[match_idx, col] if col in df_full.columns else 0.0
                features[col] = float(base) if pd.notnull(base) else 0.0

        feature_rows.append(features)
        rows_info.append((match_idx, home_team, away_team))

    X_live = pd.DataFrame(feature_rows)[feature_columns].fillna(0)

    # Prédictions ML en batch
    try:
        proba_ml = cb_clf.predict_proba(X_live)
        probs_df = pd.DataFrame(proba_ml, columns=cb_clf.classes_)
    except Exception:
        probs_df = pd.DataFrame([[0.33,0.34,0.33]] * len(X_live), columns=["home_win","draw","away_win"])

    results = {}
    for i, (match_idx, home_team, away_team) in enumerate(rows_info):
        probs_ml = {k: float(probs_df.loc[i].get(k, 0.0)) for k in ["home_win","draw","away_win"]}

        # calibration
        if calibrator and getattr(calibrator, "which", "none") != "none":
            try:
                probs_ml = calibrator.transform(probs_ml)
            except Exception:
                pass

        # paramètres Poisson
        home_row = _safe_team_row_for_match(df_tm, home_team, match_idx)
        away_row = _safe_team_row_for_match(df_tm, away_team, match_idx)

        gf_h = float(home_row.get("last5_gf", 1.2)) if pd.notnull(home_row.get("last5_gf", np.nan)) else 1.2
        ga_h = float(home_row.get("last5_ga", 1.2)) if pd.notnull(home_row.get("last5_ga", np.nan)) else 1.2
        gf_a = float(away_row.get("last5_gf", 1.2)) if pd.notnull(away_row.get("last5_gf", np.nan)) else 1.2
        ga_a = float(away_row.get("last5_ga", 1.2)) if pd.notnull(away_row.get("last5_ga", np.nan)) else 1.2

        lam_home = max(0.2, ((gf_h + ga_a) / 2.0) * home_multiplier)
        lam_away = max(0.2, ((gf_a + ga_h) / 2.0))

        pois = poisson_probs(lam_home, lam_away, max_goals=max_goals)

        final = {k: (1.0 - pois_w) * probs_ml[k] + pois_w * float(pois[k]) for k in ["home_win","draw","away_win"]}
        s = sum(final.values()) or 1.0
        final = {k: v/s for k, v in final.items()}

        final.update({
            "1X": final["home_win"] + final["draw"],
            "X2": final["away_win"] + final["draw"],
            "12": final["home_win"] + final["away_win"],
            "lambda_home": float(lam_home),
            "lambda_away": float(lam_away),
            "exp_goals_match": float(lam_home + lam_away),
        })

        # Marchés secondaires (O/U, BTTS, top scores)
        mat = pois["matrix"]
        lines = market_lines_from_matrix(mat)
        final.update(lines)
        final["matrix"] = mat

        results[match_idx] = final

    return results

# -------------------------------------------------------------
#  GÉNÉRATION COUPON AUTOMATIQUE (IA)
# -------------------------------------------------------------
def build_coupon_auto_from_rows(rows_for_select, bankroll, nb_max=3, min_prob_for_coupon=0.65, stake_cap_pct=0.03):
    """
    rows_for_select: list of dict with keys: utc, home, away, probs (and optional 'odds')
    Retourne coupon (liste de picks) avec mise suggérée.
    """
    candidates = []
    for r in rows_for_select:
        best_pick = max(["home_win","draw","away_win"], key=lambda k: r["probs"][k])
        prob = r["probs"][best_pick]
        candidates.append({**r, "best_pick": best_pick, "best_prob": prob})
    candidates = sorted(candidates, key=lambda x: x["best_prob"], reverse=True)

    selected = [c for c in candidates if c["best_prob"] >= min_prob_for_coupon][:nb_max]

    coupon = []
    for c in selected:
        pick = c["best_pick"]
        prob = c["best_prob"]
        suggested_stake = 0.0
        if c.get("odds"):
            odd = c["odds"][{"home_win":"H","draw":"D","away_win":"A"}[pick]]
            suggested_stake = stake(bankroll, prob, odd, cap=stake_cap_pct, fraction=kelly_frac)
        else:
            bonus = max(0.0, prob - min_prob_for_coupon)
            suggested_pct = min(stake_cap_pct, 0.01 + bonus * 0.1)
            suggested_stake = round(bankroll * suggested_pct, 2)

        coupon.append({
            "utc": c["utc"],
            "home": c["home"],
            "away": c["away"],
            "pick": pick,
            "prob": round(prob,4),
            "odd": c.get("odds", {}).get({"home_win":"H","draw":"D","away_win":"A"}[pick]) if c.get("odds") else None,
            "suggested_stake": suggested_stake
        })

    total_stake = sum([p["suggested_stake"] for p in coupon])
    combined_odds = None
    potential_gain = None
    if all(p["odd"] for p in coupon):
        combined_odds = np.prod([p["odd"] for p in coupon])
        potential_gain = round(total_stake * combined_odds, 2)
    return {"picks": coupon, "total_stake": total_stake, "combined_odds": combined_odds, "potential_gain": potential_gain}

# -------------------------------------------------------------
#  SIDEBAR — PARAMÈTRES
# -------------------------------------------------------------
st.sidebar.title("⚙️ Paramètres")
code_competition = st.sidebar.selectbox("Compétition", list(competitions.keys()), format_func=lambda x: competitions[x])
annee_saison_courante = st.sidebar.number_input("Saison", min_value=2018, max_value=2100, value=datetime.now().year, step=1)
max_goals = st.sidebar.slider("Max buts (matrice Poisson)", 4, 10, 7)
pois_weight = st.sidebar.slider("Poids Poisson vs ML (Poisson)", 0.0, 1.0, 0.3, 0.05)
show_correct_scores = st.sidebar.checkbox("Afficher les meilleurs scores exacts", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Bankroll & Filtre Value")
bankroll = st.sidebar.number_input("Bankroll actuelle (€)", min_value=10.0, value=100.0, step=10.0)
min_edge = st.sidebar.slider("Edge minimal (p - 1/cote)", 0.0, 0.1, 0.02, 0.005)
max_picks = st.sidebar.slider("Max paris par jour", 1, 10, 5)
kelly_frac = st.sidebar.slider("Kelly fractionnaire", 0.05, 0.5, 0.25, 0.05)
stake_cap = st.sidebar.slider("Cap mise (% bankroll)", 0.01, 0.1, 0.03, 0.005)
min_prob = st.sidebar.slider("Seuil minimal probabilité (pour accepter un pari)", 0.5, 0.9, 0.55, 0.01)

st.sidebar.markdown("---")
retrain_force = st.sidebar.checkbox("♻️ Réentraîner le modèle (forcer)", value=False)

# -------------------------------------------------------------
#  CHARGEMENT DONNÉES (historiques + saison courante)
# -------------------------------------------------------------
with st.spinner("Chargement des données…"):
    saisons_historiques = [annee_saison_courante - 2, annee_saison_courante - 1]
    df_hist = pd.concat([fetch_matches(code_competition, s) for s in saisons_historiques], ignore_index=True) if saisons_historiques else pd.DataFrame()
    df_current = fetch_matches(code_competition, annee_saison_courante)

if (df_hist is None or df_hist.empty) and (df_current is None or df_current.empty):
    st.info("Aucune donnée trouvée pour la compétition et la saison choisies.")
    st.stop()

# Concat pour features (inclut matchs joués cette saison)
df_all = pd.concat([df_hist, df_current], ignore_index=True).sort_values("utcDate").reset_index(drop=True)

# team rows & rolling stats
df_tm = build_team_match_rows(df_all)
df_tm = add_rolling_stats(df_tm, windows=(3,5,10))

# Home multiplier (par ligue)
home_multiplier = compute_home_multiplier(df_tm)

# Dataset modèle (historique uniquement)
feature_df = df_all.apply(lambda r: extract_features_for_match(r, df_tm), axis=1)
df_full = pd.concat([df_all.reset_index(drop=True), feature_df.reset_index(drop=True)], axis=1)

mask_played_full = pd.notnull(df_full["buts_domicile"])
df_model = df_full[mask_played_full].copy()
if df_model.empty:
    st.error("Pas assez de données historiques pour entraîner le modèle.")
    st.stop()

# Label multi-classes
_df_model = df_model.copy()
_df_model["result"] = _df_model.apply(
    lambda row: "home_win" if row["buts_domicile"] > row["buts_exterieur"] else ("away_win" if row["buts_domicile"] < row["buts_exterieur"] else "draw"),
    axis=1,
)

feature_columns = [c for c in df_full.columns if c.startswith("home_") or c.startswith("away_") or c in ["form_diff5","winrate_diff5"]]

X = _df_model[feature_columns].fillna(0)
y = _df_model["result"]

# -------------------------------------------------------------
#  PERSISTENCE MODÈLE + CALIBRATEUR
# -------------------------------------------------------------
def _data_signature(code_comp, season, df_hist_local, df_cur_local):
    last_dt = None
    try:
        last_dt = pd.to_datetime(pd.concat([df_hist_local["utcDate"], df_cur_local["utcDate"]]).max()).isoformat()
    except Exception:
        last_dt = "none"
    sig = f"{code_comp}|{season}|{len(df_hist_local)}|{len(df_cur_local)}|{last_dt}"
    return hashlib.md5(sig.encode()).hexdigest()

def _model_paths(code_comp, season):
    model_path = os.path.join(MODEL_DIR, f"catboost_{code_comp}_{season}.cbm")
    calib_path = os.path.join(MODEL_DIR, f"calibrator_{code_comp}_{season}.pkl")
    meta_path = os.path.join(MODEL_DIR, f"meta_{code_comp}_{season}.json")
    return model_path, calib_path, meta_path

data_sig = _data_signature(code_competition, annee_saison_courante, df_hist, df_current)
model_path, calib_path, metas_path = _model_paths(code_competition, annee_saison_courante)

def _can_reuse(model_p, calib_p, meta_p, expected_sig):
    if not (os.path.exists(model_p) and os.path.exists(calib_p) and os.path.exists(meta_p)):
        return False
    try:
        with open(meta_p, "r") as f:
            meta = json.load(f)
        return meta.get("data_sig") == expected_sig
    except Exception:
        return False

@st.cache_resource(show_spinner=False)
def _load_model_from_disk(model_p, calib_p):
    m = CatBoostClassifier()
    m.load_model(model_p)
    cal = None
    try:
        with open(calib_p, "rb") as f:
            cal = pickle.load(f)
    except Exception:
        cal = None
    return m, cal

def _save_model_to_disk(model, calibrator, model_p, calib_p, meta_p, sig):
    try:
        model.save_model(model_p)
    except Exception as e:
        st.warning(f"Erreur sauvegarde modèle: {e}")
    try:
        with open(calib_p, "wb") as f:
            pickle.dump(calibrator, f)
    except Exception as e:
        st.warning(f"Erreur sauvegarde calibrateur: {e}")
    try:
        with open(meta_p, "w") as f:
            json.dump({
                "data_sig": sig,
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "calibrator": getattr(calibrator, "which", "none")
            }, f)
    except Exception:
        pass

# -------------------------------------------------------------
#  ENTRAINEMENT (avec TSS amélioré + F1-macro pour tuning)
# -------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_model_with_cv(X_in: pd.DataFrame, y_in: pd.Series, random_state=42):
    n = len(X_in)
    cut = int(n*0.8)
    X_tr_all = X_in.iloc[:cut].copy()
    y_tr_all = y_in.iloc[:cut].copy()
    X_va_all = X_in.iloc[cut:].copy()
    y_va_all = y_in.iloc[cut:].copy()

    try:
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import f1_score
        n_splits = min(5, max(2, len(X_tr_all)//200))
        tss = TimeSeriesSplit(n_splits=n_splits)
        grid = [
            dict(iterations=350, learning_rate=0.06, depth=6, l2_leaf_reg=6),
            dict(iterations=450, learning_rate=0.05, depth=6, l2_leaf_reg=8),
            dict(iterations=500, learning_rate=0.045, depth=7, l2_leaf_reg=6),
        ]
        best_score = -np.inf
        best_params = None
        for params in grid:
            fold_scores = []
            split_ok = False
            for tr_idx, te_idx in tss.split(X_tr_all):
                split_ok = True
                X_tr, X_te = X_tr_all.iloc[tr_idx], X_tr_all.iloc[te_idx]
                y_tr, y_te = y_tr_all.iloc[tr_idx], y_tr_all.iloc[te_idx]
                m = CatBoostClassifier(
                    **params,
                    eval_metric="Accuracy",
                    random_seed=random_state,
                    verbose=0
                )
                m.fit(X_tr, y_tr)
                y_pred = m.predict(X_te)
                try:
                    score = f1_score(y_te, y_pred, average="macro")
                except Exception:
                    score = (y_pred == y_te).mean()
                fold_scores.append(float(score))
            if not split_ok:
                fold_scores = [0.0]
            mean_score = float(np.mean(fold_scores))
            if mean_score > best_score:
                best_score = mean_score
                best_params = params
        if best_params is None:
            best_params = dict(iterations=400, learning_rate=0.06, depth=6, l2_leaf_reg=6)
    except Exception:
        best_params = dict(iterations=400, learning_rate=0.06, depth=6, l2_leaf_reg=6)

    model = CatBoostClassifier(
        **best_params,
        eval_metric="Accuracy",
        random_seed=random_state,
        verbose=0,
    )
    model.fit(X_in, y_in)

    # Calibration hybride
    calibrator = HybridCalibrator()
    try:
        proba_va = model.predict_proba(X_va_all)
        proba_df_va = pd.DataFrame(proba_va, columns=list(model.classes_))
        for c in ["home_win","draw","away_win"]:
            if c not in proba_df_va.columns:
                proba_df_va[c] = 0.0
        proba_df_va = proba_df_va[["home_win","draw","away_win"]]
        calibrator.fit(proba_df_va, y_va_all)
    except Exception:
        pass
    return model, calibrator

# Chargement/Entraînement (avec persistence)
if not retrain_force and _can_reuse(model_path, calib_path, metas_path, data_sig):
    try:
        cb_clf, calibrator = _load_model_from_disk(model_path, calib_path)
        st.success("Modèle CatBoost chargé depuis le disque ✅")
    except Exception as e:
        st.warning(f"Erreur chargement modèle: {e}")
        cb_clf, calibrator = train_model_with_cv(X, y)
        _save_model_to_disk(cb_clf, calibrator, model_path, calib_path, metas_path, data_sig)
        st.success("Modèle CatBoost entraîné et sauvegardé ✅")
else:
    cb_clf, calibrator = train_model_with_cv(X, y)
    _save_model_to_disk(cb_clf, calibrator, model_path, calib_path, metas_path, data_sig)
    st.success("Modèle CatBoost entraîné et sauvegardé ✅")

# -------------------------------------------------------------
#  🏆 LIGUE DES CHAMPIONS AUJOURD'HUI (dans la sidebar, APRES entrainement)
# -------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("🏆 Ligue des Champions aujourd'hui")
df_cl_today = fetch_champions_league_today()
if df_cl_today.empty:
    st.sidebar.info("Aucun match aujourd'hui.")
else:
    try:
        # On mappe chaque match CL à un index de df_full (sécurité: fallback sur le dernier index)
        idx_map = { (r["utcDate"], r["home"], r["away"]): i for i, r in enumerate(df_full.reset_index(drop=True).to_dict("records")) }
        matches_df = pd.DataFrame([
            {
                "home": m["home"],
                "away": m["away"],
                "utc": m["utcDate"],
                "match_idx": idx_map.get((m["utcDate"], m["home"], m["away"]), int(df_full.index[-1]))
            }
            for _, m in df_cl_today.iterrows()
        ])

        batch_results = predict_matches_batch(matches_df, df_tm, df_full,
                                              feature_columns, cb_clf, calibrator,
                                              max_goals=max_goals, pois_w=pois_weight)
        rows = []
        for _, row in matches_df.iterrows():
            res = batch_results.get(row["match_idx"], {})
            rows.append({
                "Heure (UTC)": row["utc"].strftime("%H:%M"),
                "Domicile": row["home"],
                "Extérieur": row["away"],
                "Home": round(res.get("home_win",0),3),
                "Nul": round(res.get("draw",0),3),
                "Away": round(res.get("away_win",0),3),
                "BTTS": round(res.get("BTTS Yes",0),3),
                "O2.5": round(res.get("Over 2.5",0),3)
            })
        st.sidebar.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    except Exception as e:
        st.sidebar.warning(f"Erreur CL: {e}")

# -------------------------------------------------------------
#  (Les onglets UI arrivent dans la Partie 2/3 et 3/3)
# -------------------------------------------------------------
# -------------------------------------------------------------
#  UI: TABS (Prochains matchs / Analyse / Paris suggérés / Stats) + Coupon IA
# -------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(["📅 Prochains matchs", "🔍 Analyse par match", "💵 Paris suggérés", "📈 Statistiques"])

# -------------------- TAB 1 --------------------
with tab1:
    st.header("Prochains matchs ({} — {})".format(code_competition, competitions[code_competition]))

    limit_days = st.slider("Nombre de jours à afficher", 1, 30, 7, key="days_tab1")
    now_utc = datetime.now(timezone.utc)
    df_current_sorted = df_current.sort_values("utcDate") if not df_current.empty else pd.DataFrame()
    horizon = now_utc + timedelta(days=int(limit_days))
    df_upcoming = (
        df_current_sorted[(df_current_sorted["utcDate"] >= now_utc) & (df_current_sorted["utcDate"] <= horizon)].copy()
        if not df_current_sorted.empty else pd.DataFrame()
    )

    if df_upcoming.empty:
        st.info("Aucun match à venir trouvé sur l'horizon choisi.")
    else:
        df_upcoming["match_date"] = df_upcoming["utcDate"].dt.date

        # index pour retrouver idx dans df_full
        idx_map = { (r["utcDate"], r["home"], r["away"]): i for i, r in enumerate(df_full.reset_index(drop=True).to_dict("records")) }

        for match_date in sorted(df_upcoming["match_date"].unique()):
            with st.expander(f"📅 {match_date}", expanded=True):
                day_matches = df_upcoming[df_upcoming["match_date"] == match_date]

                # Préparation batch
                matches_df = pd.DataFrame([
                    {
                        "home": m["home"],
                        "away": m["away"],
                        "utc": m["utcDate"],
                        "match_idx": idx_map.get((m["utcDate"], m["home"], m["away"]), df_full.index[-1])
                    }
                    for _, m in day_matches.iterrows()
                ])

                # Prédictions en batch
                batch_results = predict_matches_batch(matches_df, df_tm, df_full,
                                                      feature_columns, cb_clf, calibrator,
                                                      max_goals=max_goals, pois_w=pois_weight)

                # Résultats tabulaires
                day_rows = []
                for _, row in matches_df.iterrows():
                    res = batch_results[row["match_idx"]]
                    day_rows.append({
                        "Heure (UTC)": row["utc"].strftime('%H:%M'),
                        "Domicile": row["home"],
                        "Extérieur": row["away"],
                        "Home": round(res["home_win"],3),
                        "Nul": round(res["draw"],3),
                        "Away": round(res["away_win"],3),
                        "1X": round(res["1X"],3),
                        "X2": round(res["X2"],3),
                        "12": round(res["12"],3),
                        "O2.5": round(res.get("Over 2.5", 0.0),3),
                        "BTTS Yes": round(res.get("BTTS Yes", 0.0),3),
                        "Top scores": ", ".join([f"{s} ({p:.1%})" for s, p in res.get("top_scores", [])]),
                    })
                df_day = pd.DataFrame(day_rows)
                st.dataframe(df_day, use_container_width=True)

# -------------------- TAB 2 --------------------
with tab2:
    st.header("Analyse détaillée d'un match")
    all_teams = sorted(pd.unique(pd.concat([df_all["home"], df_all["away"]]).dropna())) if not df_all.empty else []
    if not all_teams:
        st.info("Pas d'équipes disponibles.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            sel_home = st.selectbox("Équipe domicile", all_teams)
        with col2:
            sel_away = st.selectbox("Équipe extérieur", [t for t in all_teams if t != sel_home])

        now_utc = datetime.now(timezone.utc)
        cand = df_current[(df_current["home"]==sel_home) & (df_current["away"]==sel_away) & (df_current["utcDate"]>=now_utc)] if not df_current.empty else pd.DataFrame()
        if not cand.empty:
            match_row = cand.iloc[0]
            m = df_full[(df_full["utcDate"]==match_row["utcDate"]) & (df_full["home"]==sel_home) & (df_full["away"]==sel_away)]
            match_idx = int(m.index[0]) if not m.empty else int(df_full.index[-1])
        else:
            match_idx = int(df_full.index[-1])

        res = predict_match(sel_home, sel_away, match_idx, max_goals, pois_weight)

        colL, colR = st.columns([2,1])
        with colL:
            st.subheader("Probabilités principales")
            c1, c2, c3 = st.columns(3)
            c1.metric("Victoire Domicile", f"{res['home_win']:.1%}")
            c2.metric("Match Nul", f"{res['draw']:.1%}")
            c3.metric("Victoire Extérieur", f"{res['away_win']:.1%}")
            st.write("**Double chance** — 1X = {:.1%} | X2 = {:.1%} | 12 = {:.1%}".format(res["1X"], res["X2"], res["12"]))
            st.write("**Over/Under** — O2.5 = {:.1%} | U2.5 = {:.1%}".format(res["Over 2.5"], res["Under 2.5"]))
            st.write("**BTTS** — Yes = {:.1%} | No = {:.1%}".format(res["BTTS Yes"], res["BTTS No"]))

        with colR:
            st.subheader("Buts attendus (xG proxy)")
            st.metric("λ domicile", f"{res['lambda_home']:.2f}")
            st.metric("λ extérieur", f"{res['lambda_away']:.2f}")
            st.metric("Total attendu", f"{res['exp_goals_match']:.2f}")

        # Heatmap interactive Plotly si dispo, sinon Matplotlib
        used_plotly = False
        try:
            import plotly.graph_objects as go
            if "matrix" in res and isinstance(res["matrix"], np.ndarray):
                st.subheader("Carte de chaleur des scores probables")
                mat = res["matrix"]
                fig = go.Figure(data=go.Heatmap(
                    z=mat,
                    x=[str(i) for i in range(mat.shape[1])],
                    y=[str(i) for i in range(mat.shape[0])],
                    hovertemplate="Ext: %{x} • Dom: %{y}<br>P: %{z:.3f}<extra></extra>"
                ))
                fig.update_layout(xaxis_title="Buts extérieur", yaxis_title="Buts domicile", height=420)
                st.plotly_chart(fig, use_container_width=True)
                used_plotly = True
        except Exception:
            used_plotly = False

        if (not used_plotly) and "matrix" in res and isinstance(res["matrix"], np.ndarray):
            st.subheader("Carte de chaleur des scores probables")
            fig, ax = plt.subplots()
            ax.matshow(res["matrix"])  # couleurs par défaut
            ax.set_xlabel("Buts extérieur")
            ax.set_ylabel("Buts domicile")
            st.pyplot(fig, clear_figure=True)

        if show_correct_scores and "top_scores" in res:
            st.subheader("Scores exacts les plus probables")
            for s, p in res["top_scores"]:
                st.write(f"• {s} — {p:.2%}")

        st.caption("⚠️ Outil de modélisation probabiliste. Aucune garantie de gain. Jouez responsable.")
# -------------------- TAB 3 : PARIS SUGGÉRÉS --------------------
with tab3:
    st.header("Paris suggérés (Value + Kelly)")
    st.markdown("Téléverse un CSV d'odds (colonnes: utcDate,home,away,odd_H,odd_D,odd_A). utcDate au format ISO UTC.")
    uploaded = st.file_uploader("Charger les cotes du bookmaker (CSV)", type=["csv"])

    limit_days2 = st.slider("Horizon (jours)", 1, 30, 7, key="days_tab3")
    now_utc2 = datetime.now(timezone.utc)
    horizon2 = now_utc2 + timedelta(days=int(limit_days2))

    # Index mapping
    idx_map = { (r["utcDate"], r["home"], r["away"]): i for i, r in enumerate(df_full.reset_index(drop=True).to_dict("records")) }

    upcoming = df_all[(df_all["utcDate"]>=now_utc2) & (df_all["utcDate"]<=horizon2)].copy()
    upcoming = upcoming.sort_values("utcDate")

    # Build matches_df pour batch
    matches_df = pd.DataFrame([
        {
            "home": m["home"],
            "away": m["away"],
            "utc": m["utcDate"],
            "match_idx": idx_map.get((m["utcDate"], m["home"], m["away"]), df_full.index[-1])
        }
        for _, m in upcoming.iterrows()
    ])

    # Prédictions batch
    batch_results = predict_matches_batch(matches_df, df_tm, df_full,
                                          feature_columns, cb_clf, calibrator,
                                          max_goals=max_goals, pois_w=pois_weight)

    # Build core_rows (sans cotes pour le moment)
    core_rows = []
    for _, row in matches_df.iterrows():
        res = batch_results[row["match_idx"]]
        core_rows.append({
            "utc": row["utc"],
            "home": row["home"],
            "away": row["away"],
            "probs": {"home_win": res["home_win"], "draw": res["draw"], "away_win": res["away_win"]},
        })

    # Attach odds if provided
    if uploaded is not None:
        try:
            odds_df = pd.read_csv(uploaded)
            odds_df.columns = [c.strip() for c in odds_df.columns]
            rename_map = {"odd_h":"odd_H","odd_d":"odd_D","odd_a":"odd_A"}
            for k,v in list(rename_map.items()):
                if k in odds_df.columns and v not in odds_df.columns:
                    odds_df.rename(columns={k:v}, inplace=True)
            need = {"utcDate","home","away","odd_H","odd_D","odd_A"}
            if not need.issubset(set(odds_df.columns)):
                st.error(f"Colonnes requises manquantes: {need - set(odds_df.columns)}")
            else:
                odds_df["utcDate"] = pd.to_datetime(odds_df["utcDate"], utc=True, errors="coerce")
                for c in ["home","away"]:
                    odds_df[c] = odds_df[c].astype(str).str.strip().str.lower()
                odds_index = odds_df.set_index(["utcDate","home","away"])

                for r in core_rows:
                    key = (r["utc"], str(r["home"]).strip().lower(), str(r["away"]).strip().lower())
                    if key in odds_index.index:
                        rr = odds_index.loc[key]
                        try:
                            r["odds"] = {"H": float(rr["odd_H"]), "D": float(rr["odd_D"]), "A": float(rr["odd_A"])}
                        except Exception:
                            pass
        except Exception as e:
            st.error(f"Erreur lecture CSV: {e}")

    # If odds present anywhere, run selection
    if any("odds" in r for r in core_rows):
        rows_for_select = [r for r in core_rows if "odds" in r]
        picks = select_bets(rows_for_select, bankroll, min_edge=min_edge, max_picks=max_picks,
                            kelly_frac=kelly_frac, stake_cap=stake_cap, min_prob=min_prob)
        if not picks:
            st.info("Aucun pari avec edge suffisant aux paramètres actuels.")
        else:
            df_picks = pd.DataFrame(picks)
            df_picks["utc"] = df_picks["utc"].dt.strftime('%Y-%m-%d %H:%M UTC')
            st.dataframe(df_picks, use_container_width=True)

            # Export log CSV
            csv_buf = io.StringIO()
            df_picks.to_csv(csv_buf, index=False)
            st.download_button("⬇️ Télécharger ces paris (CSV)", data=csv_buf.getvalue(), file_name="picks_value_kelly.csv", mime="text/csv")
    else:
        st.warning("Charge un CSV de cotes pour calculer les paris value + mise Kelly.")

    # --- Section coupon automatique basée sur les probabilités ML/Poisson ---
    st.markdown("---")
    st.subheader("🎟️ Coupon automatique proposé par l'IA (sans cotes)")
    st.write("L'IA sélectionne les matchs les plus probables (selon la probabilité du meilleur pick).")
    nb_max_coupon = st.number_input("Nombre max de matchs sur le coupon", min_value=1, max_value=6, value=3, step=1)
    seuil_coupon = st.slider("Seuil minimal de probabilité pour inclure un match dans le coupon", min_value=0.50, max_value=0.90, value=0.65, step=0.01)

    rows_for_coupon = list(core_rows)  # même format
    coupon_struct = build_coupon_auto_from_rows(rows_for_coupon, bankroll, nb_max=nb_max_coupon,
                                                min_prob_for_coupon=seuil_coupon, stake_cap_pct=stake_cap)
    picks_coupon = coupon_struct["picks"]
    if not picks_coupon:
        st.info("Aucun match ne dépasse le seuil choisi pour construire un coupon.")
    else:
        st.success(f"Coupon IA — {len(picks_coupon)} match(es) sélectionné(s)")
        for p in picks_coupon:
            st.write(f"• {p['home']} vs {p['away']} → {p['pick']} — prob {p['prob']:.1%} — mise suggérée €{p['suggested_stake']:.2f} {'(cote: '+str(p['odd'])+')' if p['odd'] else ''}")
        st.write(f"**Mise totale proposée:** €{coupon_struct['total_stake']:.2f}")
        if coupon_struct["combined_odds"] is not None:
            st.write(f"**Cote combinée:** {coupon_struct['combined_odds']:.2f} — **Gain potentiel:** €{coupon_struct['potential_gain']:.2f}")

        # Download coupon JSON or TXT
        st.download_button("📥 Télécharger coupon (JSON)", data=json.dumps(coupon_struct, indent=2, default=str), file_name="coupon_ia.json", mime="application/json")
        txt_lines = []
        txt_lines.append("COUPON IA")
        for p in picks_coupon:
            txt_lines.append(f"{p['home']} vs {p['away']} | Pick: {p['pick']} | Prob: {p['prob']:.2%} | Mise: €{p['suggested_stake']:.2f} | Cote: {p['odd'] if p['odd'] else 'N/A'}")
        txt_lines.append(f"Mise totale: €{coupon_struct['total_stake']:.2f}")
        if coupon_struct["combined_odds"] is not None:
            txt_lines.append(f"Cote combinée: {coupon_struct['combined_odds']:.2f}")
            txt_lines.append(f"Gain potentiel: €{coupon_struct['potential_gain']:.2f}")
        coupon_txt = "\n".join(txt_lines)
        st.download_button("📥 Télécharger coupon (TXT)", data=coupon_txt.encode("utf-8"), file_name="coupon_ia.txt", mime="text/plain")

# -------------------- TAB 4 --------------------
with tab4:
    st.header("Statistiques globales (saisons N-2 à N)")
    if df_tm.empty:
        st.info("Pas assez de données pour construire des stats globales.")
    else:
        agg = df_tm[df_tm["played"]].groupby("team").agg(
            matchs=("team","size"),
            buts_pour=("goals_for","mean"),
            buts_contre=("goals_against","mean"),
            winrate=("result_team", lambda s: (s==1).mean())
        ).reset_index().sort_values(["winrate","buts_pour"], ascending=[False, False])
        st.dataframe(agg, use_container_width=True)
        st.markdown("**Astuce :** filtrez le tableau (barre de recherche en haut à droite) pour trouver votre équipe.")

# -------------------------------------------------------------
#  FOOTER
# -------------------------------------------------------------
st.caption("Créer par ANTOINE KAKAWAH — ❤️ et NKJR  •  Batch ML/Poisson + Calibration sécurisée + Persistence")
