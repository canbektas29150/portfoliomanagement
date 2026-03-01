import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.operators.sampling.rnd import BinaryRandomSampling
from pymoo.optimize import minimize

from xgboost import XGBClassifier


# ==========================================
# 0) DOSYALAR
# ==========================================
TRAIN_FILE = "data.xlsx"
PORTFOLIO_FILE = "portfolio.xlsx"
EXCEL_OUT = "portfolio_results_OPTIMAL_timephased_feasible.xlsx"

# ==========================================
# EXTRA CONFIG: Weight Stability / Bootstrap
# ==========================================
RUN_BOOTSTRAP_WEIGHT_STABILITY = True
BOOTSTRAP_N = 30                 # 20-50 arası makul
BOOTSTRAP_TEST_SIZE = 0.2
BOOTSTRAP_OUT_CSV = "WEIGHT_STABILITY_METRICS.csv"
BOOTSTRAP_SEED_BASE = 1000       # deterministik olsun diye

# Bootstrap sırasında hız için (istersen büyüt)
BOOT_RF_N_ESTIMATORS = 160
BOOT_XGB_N_ESTIMATORS = 200


# ==========================================
# 0.5) METRIC HELPERS (WMAPE / MASE / COSINE)
# ==========================================
def wmape(actual: np.ndarray, pred: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    eps = 1e-10
    return (np.abs(actual - pred).sum() / (np.abs(actual).sum() + eps)) * 100


def mase(actual: np.ndarray, pred: np.ndarray, seasonality: int = 1) -> float:
    """
    MASE = MAE(model) / MAE(naive)
    Burada naive: actual[t] ~ actual[t-seasonality]
    """
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    eps = 1e-10

    mae_model = np.abs(actual - pred).mean()

    m = int(seasonality)
    if actual.size <= m:
        return float("nan")

    mae_naive = np.abs(actual[m:] - actual[:-m]).mean()
    return float(mae_model / (mae_naive + eps))


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    eps = 1e-10
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + eps))


def monthly_vector_from_scores(df_port: pd.DataFrame, score_col: str) -> np.ndarray:
    """
    start_month'e göre skorların aylık toplamını 12 boyutlu vektör döndürür.
    """
    return (
        df_port.groupby("start_month")[score_col]
        .sum()
        .reindex(range(1, 13), fill_value=0.0)
        .values.astype(float)
    )


def distribution_metrics_vs_uniform(monthly_values: np.ndarray, seasonality: int = 1) -> dict:
    """
    Weight'lerin ürettiği skorların aylara dağılımını ölçmek için:
    - Uniform baseline = toplamı 12 aya eşit dağıt
    - WMAPE / MASE: monthly_values ile uniform (aynı ölçekte)
    - Cosine: pay(share) vektörleri arasında (şekil/kompozisyon)
    """
    mv = np.asarray(monthly_values, dtype=float)
    total = float(mv.sum())
    uniform = np.full(12, total / 12.0) if total > 0 else np.zeros(12)

    mv_share = mv / (mv.sum() + 1e-10)
    uniform_share = uniform / (uniform.sum() + 1e-10) if uniform.sum() > 0 else np.zeros(12)

    return {
        "Total": total,
        "WMAPE_vs_Uniform_%": wmape(mv, uniform),
        "MASE_vs_Uniform": mase(mv, uniform, seasonality=seasonality),
        "Cosine_vs_UniformShare": cosine_sim(mv_share, uniform_share),
    }


def summarize_bootstrap(df: pd.DataFrame, cols: list[str], title: str):
    print("\n" + "=" * 62)
    print(title)
    print("=" * 62)
    for c in cols:
        s = df[c].dropna()
        if len(s) == 0:
            print(f"{c}: (no data)")
            continue
        print(
            f"{c}: mean={s.mean():.6f} | std={s.std(ddof=1):.6f} | "
            f"p50={s.quantile(0.5):.6f} | p90={s.quantile(0.9):.6f} | "
            f"min={s.min():.6f} | max={s.max():.6f}"
        )


def run_bootstrap_weight_stability(
    df_train: pd.DataFrame,
    df_portfolio_raw: pd.DataFrame,
    all_feats: list[str],
    feat_benefit: list[str],
    feat_risk: list[str],
    y_col: str = "Status_Train",
    n_boot: int = 30,
    test_size: float = 0.2,
    seed_base: int = 1000
) -> pd.DataFrame:
    """
    Her iterasyonda:
    - Train split farklı random_state ile oluşturulur
    - RF & XGB fit edilir
    - feature importance kombine edilir -> w_b, w_r
    - scaler fit edilir -> portfolio transform
    - Final_Benefit_Score / Final_Risk_Score çıkar
    - Aylık score dağılımının (vs uniform) WMAPE/MASE/Cosine metrikleri hesaplanır
    """
    rows = []
    X_full = df_train[all_feats]
    y_full = df_train[y_col].values

    for i in range(n_boot):
        rs = seed_base + i

        X_tr, X_te, y_tr, y_te = train_test_split(
            X_full, y_full,
            test_size=test_size,
            random_state=rs,
            stratify=y_full if len(np.unique(y_full)) > 1 else None
        )

        rf = RandomForestClassifier(n_estimators=BOOT_RF_N_ESTIMATORS, random_state=rs)
        rf.fit(X_tr, y_tr)

        xgb = XGBClassifier(
            eval_metric="logloss",
            random_state=rs,
            n_estimators=BOOT_XGB_N_ESTIMATORS,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9
        )
        xgb.fit(X_tr, y_tr)

        # AUC
        auc_rf = roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1]) if len(np.unique(y_te)) > 1 else np.nan
        auc_xgb = roc_auc_score(y_te, xgb.predict_proba(X_te)[:, 1]) if len(np.unique(y_te)) > 1 else np.nan

        # Kombine importance (AUC ağırlıklı)
        if np.isnan(auc_rf) and np.isnan(auc_xgb):
            w_model_rf = 0.5
            w_model_xgb = 0.5
        else:
            a_rf = 0.0 if np.isnan(auc_rf) else float(auc_rf)
            a_xg = 0.0 if np.isnan(auc_xgb) else float(auc_xgb)
            denom = max(1e-9, a_rf + a_xg)
            w_model_rf = a_rf / denom
            w_model_xgb = a_xg / denom

        combined_importance = (rf.feature_importances_ * w_model_rf) + (xgb.feature_importances_ * w_model_xgb)
        feat_map = dict(zip(all_feats, combined_importance))

        raw_w_b = np.array([feat_map[f] for f in feat_benefit], dtype=float)
        raw_w_r = np.array([feat_map[f] for f in feat_risk], dtype=float)

        w_b = raw_w_b / raw_w_b.sum() if raw_w_b.sum() > 0 else np.ones(len(raw_w_b)) / len(raw_w_b)
        w_r = raw_w_r / raw_w_r.sum() if raw_w_r.sum() > 0 else np.ones(len(raw_w_r)) / len(raw_w_r)

        # scaler + portfolio skorları
        scaler = MinMaxScaler()
        scaler.fit(X_tr)  # kritik: sadece train fold

        df_portfolio = df_portfolio_raw.copy()
        X_port_scaled = pd.DataFrame(scaler.transform(df_portfolio[all_feats]), columns=all_feats)

        df_portfolio["Final_Benefit_Score"] = X_port_scaled[feat_benefit].dot(w_b)
        df_portfolio["Final_Risk_Score"] = X_port_scaled[feat_risk].dot(w_r)

        # Aylık dağılım vektörleri
        ben_month = monthly_vector_from_scores(df_portfolio, "Final_Benefit_Score")
        risk_month = monthly_vector_from_scores(df_portfolio, "Final_Risk_Score")

        ben_m = distribution_metrics_vs_uniform(ben_month, seasonality=1)
        risk_m = distribution_metrics_vs_uniform(risk_month, seasonality=1)

        rows.append({
            "iter": i,
            "seed": rs,
            "auc_rf": auc_rf,
            "auc_xgb": auc_xgb,
            "w_model_rf": w_model_rf,
            "w_model_xgb": w_model_xgb,

            "benefit_total": ben_m["Total"],
            "benefit_wmape_%": ben_m["WMAPE_vs_Uniform_%"],
            "benefit_mase": ben_m["MASE_vs_Uniform"],
            "benefit_cosine": ben_m["Cosine_vs_UniformShare"],

            "risk_total": risk_m["Total"],
            "risk_wmape_%": risk_m["WMAPE_vs_Uniform_%"],
            "risk_mase": risk_m["MASE_vs_Uniform"],
            "risk_cosine": risk_m["Cosine_vs_UniformShare"],
        })

    return pd.DataFrame(rows)


# ==========================================
# 1) PARSE / PREPROCESS
# ==========================================
def parse_numeric(val):
    if pd.isna(val):
        return 0.0
    s = str(val).lower().replace(" usd", "").replace(",", "").replace("humanday", "").strip()

    if s == "all":
        return 10.0

    # 5k -> 5000
    if "k" in s and s.replace("k", "").replace(".", "").isdigit():
        s = s.replace("k", "000")

    # 10+ -> 10
    if "+" in s:
        try:
            return float(s.replace("+", ""))
        except:
            return 0.0

    # 5-10 -> 7.5
    if "-" in s:
        parts = s.split("-")
        if len(parts) == 2:
            try:
                return (float(parts[0]) + float(parts[1])) / 2.0
            except:
                pass

    try:
        return float(s)
    except:
        return 0.0


def preprocess_projects(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df.columns = [c.strip() if isinstance(c, str) else str(c) for c in df.columns]

    # Benefit
    df["return_score"] = df["Total Amount of Return (USD)"].apply(parse_numeric)
    df["efficiency_score"] = df["Total Amount of Efficiency (HumanDay)"].apply(parse_numeric)
    df["strategic_score"] = pd.to_numeric(
        df["How well does this project serve related Strategic Theme?"],
        errors="coerce"
    ).fillna(0)
    df["capability_score"] = pd.to_numeric(
        df["How well does this project serve related Capability?"],
        errors="coerce"
    ).fillna(0)
    df["segment_score"] = df["Number of Business Segments Will Benefit From"].map(
        {"All": 5, "5+": 5, "5-2": 3.5, "2-": 1}
    ).fillna(0)
    df["portfolio_role_score"] = 0

    # Risk
    df["market_risk_score"] = 0
    df["external_cap_risk"] = df["External capacities is needed?"].map({"Yes": 1, "No": 0}).fillna(0)
    df["complexity_score"] = df["Implementation Complexity"].map({"High": 3, "Medium": 2, "Low": 1}).fillna(1)
    df["resource_avail_risk"] = df["Are the internal capacities needed for the project avaliable?"].map({"No": 1, "Yes": 0}).fillna(0)
    df["knowhow_score"] = df["Internal Know-How Level"].map({"High": 1, "Medium": 2, "Low": 3}).fillna(2)

    # CAPEX
    capex_nonit = df.get("Total Amount of CAPEX (Non-IT/USD)", 0)
    capex_it = df.get("Total Amount of CAPEX (IT/USD)", 0)
    df["capex"] = capex_nonit.fillna(0) + capex_it.fillna(0)

    # Effort
    df["effort_nonit"] = df.get("Total Internal Effort (Non-IT HumanDay)", 0).fillna(0)
    df["effort_it"] = df.get("Total Internal Effort (IT HumanDay)", 0).fillna(0)
    df["effort_total"] = df["effort_nonit"] + df["effort_it"]

    # Financial / non-financial
    df["is_financial"] = df["Project Return Type"].apply(
        lambda x: 1 if str(x).strip().lower() == "monetary" else 0
    )

    # Dates
    df["start_date"] = pd.to_datetime(df["Estimated Start Date (By Function)"], errors="coerce")
    df["start_month"] = df["start_date"].dt.month.fillna(1).astype(int)
    df["start_year"] = df["start_date"].dt.year.fillna(2025).astype(int)

    return df


# ==========================================
# 2) TIME-PHASING HELPERS
# ==========================================
def get_duration_months(df: pd.DataFrame) -> np.ndarray:
    for col in ["Duration (Months)", "Duration Months", "Project Duration (Months)"]:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").fillna(1).clip(lower=1).astype(int).values

    end_col_candidates = ["Estimated End Date (By Function)", "Estimated End Date", "Planned End Date"]
    end_col = next((c for c in end_col_candidates if c in df.columns), None)
    if end_col is not None:
        start = pd.to_datetime(df["Estimated Start Date (By Function)"], errors="coerce")
        end = pd.to_datetime(df[end_col], errors="coerce")
        dur = ((end.dt.year - start.dt.year) * 12 + (end.dt.month - start.dt.month) + 1)
        return dur.fillna(1).clip(lower=1).astype(int).values

    return np.ones(len(df), dtype=int)


def build_monthly_distribution(start_months: np.ndarray, durations: np.ndarray) -> np.ndarray:
    n = len(start_months)
    dist = np.zeros((n, 12), dtype=float)

    for i in range(n):
        sm = int(start_months[i])
        sm = 1 if sm < 1 or sm > 12 else sm
        d = max(1, int(durations[i]))

        months = [(sm - 1 + k) for k in range(d)]
        months = [m for m in months if 0 <= m < 12]  # yıl taşmasını kırp

        if len(months) == 0:
            dist[i, sm - 1] = 1.0
        else:
            dist[i, months] = 1.0 / len(months)

    return dist


def detect_mandatory_mask(df: pd.DataFrame) -> np.ndarray:
    col = "Regulatory Requirements or Contractual Obligations"
    if col not in df.columns:
        return np.zeros(len(df), dtype=bool)

    s = df[col].astype(str).str.strip().str.lower()
    mandatory_mask = (
        s.isin(["yes", "true", "1"]) |
        s.str.contains("mandatory|required|obligation|regulat|contract", na=False)
    )
    return mandatory_mask.values


def mandatory_monthly_loads_timephased(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Mandatory projeleri duration/dağıtım ile AY AY yayarak gerçek minimum yükü çıkarır.
    """
    mand_mask = detect_mandatory_mask(df)
    if mand_mask.sum() == 0:
        return np.zeros(12), np.zeros(12)

    durs = get_duration_months(df)
    dist = build_monthly_distribution(df["start_month"].values.astype(int), durs)

    it_vec = df["effort_it"].values.astype(float) * mand_mask.astype(int)
    nonit_vec = df["effort_nonit"].values.astype(float) * mand_mask.astype(int)

    mand_it = (it_vec[:, None] * dist).sum(axis=0)
    mand_nonit = (nonit_vec[:, None] * dist).sum(axis=0)
    return mand_it, mand_nonit


# ==========================================
# 3) VERİYİ OKU
# ==========================================
print("\n--- [1/5] Veriler Yükleniyor ve Temizleniyor ---")
train_raw = pd.read_excel(TRAIN_FILE, header=1, engine="openpyxl")
portfolio_raw = pd.read_excel(PORTFOLIO_FILE, header=1, engine="openpyxl")

df_train = preprocess_projects(train_raw)
df_portfolio = preprocess_projects(portfolio_raw)

feat_benefit = [
    "return_score", "efficiency_score", "strategic_score",
    "capability_score", "segment_score", "portfolio_role_score"
]
feat_risk = [
    "market_risk_score", "external_cap_risk", "complexity_score",
    "resource_avail_risk", "knowhow_score"
]
all_feats = feat_benefit + feat_risk


# ==========================================
# 4) ML: AĞIRLIK (RF + XGB)
# ==========================================
print("--- [2/5] ML: Kriter Ağırlıkları (RF + XGB) ---")
np.random.seed(42)
noise = np.random.normal(0, 0.1, len(df_train))

metric = (df_train["return_score"] / (df_train["return_score"].max() + 1)) * 0.5 + \
         (df_train["strategic_score"] / 10) * 0.3 - \
         (df_train["complexity_score"] / 3) * 0.2 + noise

df_train["Status_Train"] = (metric > metric.median()).astype(int)

X = df_train[all_feats]
y = df_train["Status_Train"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_tr, y_tr)

xgb = XGBClassifier(
    eval_metric="logloss",
    random_state=42,
    n_estimators=300,
    max_depth=4,
    learning_rate=0.08,
    subsample=0.9,
    colsample_bytree=0.9
)
xgb.fit(X_tr, y_tr)

auc_rf = roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1])
auc_xgb = roc_auc_score(y_te, xgb.predict_proba(X_te)[:, 1])
print(f"   -> AUC: RF={auc_rf:.3f}, XGB={auc_xgb:.3f}")

total_auc = max(1e-9, auc_rf + auc_xgb)
w_model_rf = auc_rf / total_auc
w_model_xgb = auc_xgb / total_auc

combined_importance = (rf.feature_importances_ * w_model_rf) + (xgb.feature_importances_ * w_model_xgb)
feat_map = dict(zip(all_feats, combined_importance))

raw_w_b = np.array([feat_map[f] for f in feat_benefit], dtype=float)
raw_w_r = np.array([feat_map[f] for f in feat_risk], dtype=float)
w_b = raw_w_b / raw_w_b.sum() if raw_w_b.sum() > 0 else np.ones(len(raw_w_b)) / len(raw_w_b)
w_r = raw_w_r / raw_w_r.sum() if raw_w_r.sum() > 0 else np.ones(len(raw_w_r)) / len(raw_w_r)

scaler = MinMaxScaler()
scaler.fit(df_train[all_feats])

X_port_scaled = pd.DataFrame(scaler.transform(df_portfolio[all_feats]), columns=all_feats)
df_portfolio["Final_Benefit_Score"] = X_port_scaled[feat_benefit].dot(w_b)
df_portfolio["Final_Risk_Score"] = X_port_scaled[feat_risk].dot(w_r)
print("   -> Portfolio projelerine Benefit/Risk skorları atandı.")

# ==========================================
# 4.5) BOOTSTRAP: WEIGHT STABILITY REPORT
# ==========================================
if RUN_BOOTSTRAP_WEIGHT_STABILITY:
    print("\n--- [2.5/5] BOOTSTRAP: Weight/Score dağılım stabilitesi ---")
    boot_df = run_bootstrap_weight_stability(
        df_train=df_train,
        df_portfolio_raw=df_portfolio,
        all_feats=all_feats,
        feat_benefit=feat_benefit,
        feat_risk=feat_risk,
        y_col="Status_Train",
        n_boot=BOOTSTRAP_N,
        test_size=BOOTSTRAP_TEST_SIZE,
        seed_base=BOOTSTRAP_SEED_BASE
    )

    # CSV kaydet
    boot_df.to_csv(BOOTSTRAP_OUT_CSV, index=False)
    print(f"[INFO] Bootstrap metrikleri kaydedildi: {BOOTSTRAP_OUT_CSV}")

    # Özet bas
    summarize_bootstrap(
        boot_df,
        cols=["auc_rf", "auc_xgb", "w_model_rf", "w_model_xgb"],
        title="BOOTSTRAP MODEL QUALITY (AUC & model ağırlıkları)"
    )
    summarize_bootstrap(
        boot_df,
        cols=["benefit_wmape_%", "benefit_mase", "benefit_cosine",
              "risk_wmape_%", "risk_mase", "risk_cosine"],
        title="BOOTSTRAP SCORE DISTRIBUTION METRICS (vs Uniform)"
    )


# ==========================================
# 5) ML: AYLIK CAPEX LIMIT TAHMİNİ
# ==========================================
print("--- [3/5] ML: Aylık CAPEX Limitleri (Regression) ---")

historical = df_train[df_train["start_year"] < 2026].groupby(["start_year", "start_month"])["capex"].sum().reset_index()
historical.columns = ["Year", "Month", "Total_Approved_Capex"]

# Daha fizibıl: 0.85
TOTAL_ANNUAL_BUDGET = df_portfolio["capex"].sum() * 0.85
final_monthly_budgets = np.full(12, TOTAL_ANNUAL_BUDGET / 12.0)

if (not historical.empty) and (len(historical) > 5):
    rf_reg = RandomForestRegressor(n_estimators=300, random_state=42)
    rf_reg.fit(historical[["Month"]], historical["Total_Approved_Capex"])

    future_months = pd.DataFrame({"Month": range(1, 13)})
    pred = rf_reg.predict(future_months)
    if pred.sum() > 0:
        final_monthly_budgets = (pred / pred.sum()) * TOTAL_ANNUAL_BUDGET

months_name = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
               "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık"]

print(f"\n{'AY':<10} | {'CAPEX LİMİT ($)':<18}")
print("-" * 33)
for m, bud in zip(months_name, final_monthly_budgets):
    print(f"{m:<10} | {bud:,.0f}")
print("-" * 33)


# ==========================================
# 6) PORTFOLIO'YA GÖRE AYLIK KAPASİTE KALİBRASYONU (IT / Non-IT)
# ==========================================
print("\n--- [3.5/5] Portfolio'ya göre IT/Non-IT aylık kapasite kalibrasyonu ---")

mand_it_by_month, mand_nonit_by_month = mandatory_monthly_loads_timephased(df_portfolio)

annual_it_cap = df_portfolio["effort_it"].sum() * 0.60
annual_nonit_cap = df_portfolio["effort_nonit"].sum() * 0.60

it_month_weights = df_portfolio.groupby("start_month")["effort_it"].sum().reindex(range(1, 13), fill_value=0).values.astype(float)
nonit_month_weights = df_portfolio.groupby("start_month")["effort_nonit"].sum().reindex(range(1, 13), fill_value=0).values.astype(float)

it_ratios = it_month_weights / (it_month_weights.sum() + 1e-9)
nonit_ratios = nonit_month_weights / (nonit_month_weights.sum() + 1e-9)

monthly_it_limits = it_ratios * annual_it_cap
monthly_nonit_limits = nonit_ratios * annual_nonit_cap

buffer = 1.10
monthly_it_limits = np.maximum(monthly_it_limits, mand_it_by_month * buffer)
monthly_nonit_limits = np.maximum(monthly_nonit_limits, mand_nonit_by_month * buffer)

print("[INFO] Mandatory IT load (time-phased):", np.round(mand_it_by_month, 1))
print("[INFO] Monthly IT limits (calibrated):", np.round(monthly_it_limits, 1))
print("[INFO] Mandatory NonIT load (time-phased):", np.round(mand_nonit_by_month, 1))
print("[INFO] Monthly NonIT limits (calibrated):", np.round(monthly_nonit_limits, 1))


# ==========================================
# 7) OPTIMIZATION (MANDATORY FIXED = ALWAYS SELECTED)
# ==========================================
print("\n--- [4/5] Optimizasyon (NSGA-II / Time-Phased / Mandatory Fixed) ---")

mand_mask = detect_mandatory_mask(df_portfolio)
mandatory_df = df_portfolio[mand_mask].reset_index(drop=True).copy()
optional_df = df_portfolio[~mand_mask].reset_index(drop=True).copy()

print(f"[INFO] Mandatory count = {len(mandatory_df)}, Optional count = {len(optional_df)}")

mand_dur = get_duration_months(mandatory_df) if len(mandatory_df) > 0 else np.array([], dtype=int)
opt_dur = get_duration_months(optional_df) if len(optional_df) > 0 else np.array([], dtype=int)

mand_dist = build_monthly_distribution(mandatory_df["start_month"].values.astype(int), mand_dur) if len(mandatory_df) > 0 else np.zeros((0, 12))
opt_dist = build_monthly_distribution(optional_df["start_month"].values.astype(int), opt_dur) if len(optional_df) > 0 else np.zeros((0, 12))


class PortfolioProblem(ElementwiseProblem):
    """
    Decision variables sadece OPTIONAL projeler.
    Mandatory projeler evaluate içinde otomatik seçili kabul edilir.
    """
    def __init__(self,
                 mandatory_df: pd.DataFrame,
                 optional_df: pd.DataFrame,
                 mand_dist: np.ndarray,
                 opt_dist: np.ndarray,
                 monthly_capex_limits: np.ndarray,
                 monthly_it_limits: np.ndarray,
                 monthly_nonit_limits: np.ndarray,
                 alpha: float,
                 beta: float,
                 sa_min: float,
                 min_per_bu: dict):

        self.mand = mandatory_df.copy()
        self.opt = optional_df.copy()
        self.mand_dist = mand_dist
        self.opt_dist = opt_dist

        self.monthly_capex_limits = np.asarray(monthly_capex_limits, dtype=float).reshape(12)
        self.monthly_it_limits = np.asarray(monthly_it_limits, dtype=float).reshape(12)
        self.monthly_nonit_limits = np.asarray(monthly_nonit_limits, dtype=float).reshape(12)

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.sa_min = float(sa_min)
        self.min_per_bu = dict(min_per_bu)

        n_constraints = 12 + 12 + 12 + 3 + len(self.min_per_bu)

        super().__init__(
            n_var=len(self.opt),
            n_obj=2,
            n_ieq_constr=n_constraints,
            xl=0, xu=1
        )

    def _evaluate(self, x, out, *args, **kwargs):
        x_opt = (np.asarray(x) > 0.5).astype(int)

        benefit = 0.0
        risk = 0.0

        if len(self.mand) > 0:
            benefit += float(self.mand["Final_Benefit_Score"].sum())
            risk += float(self.mand["Final_Risk_Score"].sum())

        if len(self.opt) > 0:
            benefit += float(np.sum(self.opt["Final_Benefit_Score"].values * x_opt))
            risk += float(np.sum(self.opt["Final_Risk_Score"].values * x_opt))

        f1 = -benefit
        f2 = risk

        g = []

        if len(self.mand) > 0:
            mand_capex = (self.mand["capex"].values.astype(float)[:, None] * self.mand_dist).sum(axis=0)
            mand_it = (self.mand["effort_it"].values.astype(float)[:, None] * self.mand_dist).sum(axis=0)
            mand_nonit = (self.mand["effort_nonit"].values.astype(float)[:, None] * self.mand_dist).sum(axis=0)
        else:
            mand_capex = np.zeros(12)
            mand_it = np.zeros(12)
            mand_nonit = np.zeros(12)

        if len(self.opt) > 0:
            opt_capex_vec = self.opt["capex"].values.astype(float) * x_opt
            opt_it_vec = self.opt["effort_it"].values.astype(float) * x_opt
            opt_nonit_vec = self.opt["effort_nonit"].values.astype(float) * x_opt

            opt_capex = (opt_capex_vec[:, None] * self.opt_dist).sum(axis=0)
            opt_it = (opt_it_vec[:, None] * self.opt_dist).sum(axis=0)
            opt_nonit = (opt_nonit_vec[:, None] * self.opt_dist).sum(axis=0)
        else:
            opt_capex = np.zeros(12)
            opt_it = np.zeros(12)
            opt_nonit = np.zeros(12)

        monthly_capex = mand_capex + opt_capex
        monthly_it = mand_it + opt_it
        monthly_nonit = mand_nonit + opt_nonit

        for m in range(12):
            g.append(monthly_capex[m] - self.monthly_capex_limits[m])

        for m in range(12):
            g.append(monthly_it[m] - self.monthly_it_limits[m])

        for m in range(12):
            g.append(monthly_nonit[m] - self.monthly_nonit_limits[m])

        n_mand = len(self.mand)
        n_opt_sel = int(x_opt.sum())
        n_sel = n_mand + n_opt_sel

        if n_sel > 0:
            n_fin = 0.0
            total_sa = 0.0

            if len(self.mand) > 0:
                n_fin += float(self.mand["is_financial"].sum())
                total_sa += float(self.mand["strategic_score"].sum())

            if len(self.opt) > 0:
                n_fin += float(np.sum(self.opt["is_financial"].values * x_opt))
                total_sa += float(np.sum(self.opt["strategic_score"].values * x_opt))

            n_nonfin = n_sel - n_fin

            g.append(self.alpha * n_sel - n_fin)
            g.append(n_nonfin - self.beta * n_sel)
            g.append(self.sa_min - total_sa)
        else:
            g.extend([0, 0, self.sa_min])

        for bu_name, min_limit in self.min_per_bu.items():
            count = 0
            if len(self.mand) > 0:
                count += int((self.mand["Function"].astype(str).values == str(bu_name)).sum())

            if len(self.opt) > 0:
                mask_opt = (self.opt["Function"].astype(str).values == str(bu_name))
                count += int(np.sum(x_opt[mask_opt]))

            g.append(min_limit - count)

        out["F"] = [f1, f2]
        out["G"] = np.array(g, dtype=float)

        out["monthly_capex"] = monthly_capex
        out["monthly_it"] = monthly_it
        out["monthly_nonit"] = monthly_nonit


available_functions = df_portfolio["Function"].dropna().unique()
min_bu_constraints = {func: 0 for func in available_functions}

alpha = 0.50
beta = 0.50
sa_min = 50

problem = PortfolioProblem(
    mandatory_df=mandatory_df,
    optional_df=optional_df,
    mand_dist=mand_dist,
    opt_dist=opt_dist,
    monthly_capex_limits=final_monthly_budgets,
    monthly_it_limits=monthly_it_limits,
    monthly_nonit_limits=monthly_nonit_limits,
    alpha=alpha,
    beta=beta,
    sa_min=sa_min,
    min_per_bu=min_bu_constraints
)

constraint_names = []
for m in range(1, 13):
    constraint_names.append(f"Month {m} CAPEX ≤ Limit")
for m in range(1, 13):
    constraint_names.append(f"Month {m} IT Effort ≤ Limit")
for m in range(1, 13):
    constraint_names.append(f"Month {m} Non-IT Effort ≤ Limit")
constraint_names += [
    "Min Financial Ratio (α)",
    "Max Non-Financial Ratio (β)",
    "Min Strategic Alignment Sum"
]
for bu_name in min_bu_constraints.keys():
    constraint_names.append(f"Min #Projects in BU '{bu_name}'")

algorithm = NSGA2(
    pop_size=160,
    n_offsprings=240,
    sampling=BinaryRandomSampling(),
    crossover=TwoPointCrossover(),
    mutation=BitflipMutation(),
    eliminate_duplicates=True
)

res = minimize(problem, algorithm, ("n_gen", 500), seed=1, verbose=False)


# ==========================================
# 8) SONUÇ SEÇİMİ + RAPORLAMA (EN OPTIMAL FİZIBL)
# ==========================================
print("\n--- [5/5] Sonuçlar / Fizibilite / En Optimal Senaryo ---")

alg = res.algorithm if hasattr(res, "algorithm") else algorithm
pop = getattr(alg, "pop", None)

if pop is None or len(pop) == 0:
    print("❌ NSGA-II popülasyon üretemedi.")
    raise SystemExit()

X_res = np.atleast_2d(pop.get("X"))
F = np.atleast_2d(pop.get("F"))

G_list = []
monthly_caps = []
monthly_its = []
monthly_nonits = []

for sol in X_res:
    out = {}
    problem._evaluate(sol, out)
    G_list.append(out["G"])
    monthly_caps.append(out["monthly_capex"])
    monthly_its.append(out["monthly_it"])
    monthly_nonits.append(out["monthly_nonit"])

G = np.array(G_list, dtype=float)
monthly_caps = np.array(monthly_caps, dtype=float)
monthly_its = np.array(monthly_its, dtype=float)
monthly_nonits = np.array(monthly_nonits, dtype=float)

pos_viol = np.maximum(0, G)
total_violation = pos_viol.sum(axis=1)
feasible = (G <= 0).all(axis=1)

if not feasible.any():
    print("\n❌ Hiç fizibıl çözüm yok. En çok patlayan kısıtlar:")
    avg_viol = pos_viol.mean(axis=0)
    max_viol = pos_viol.max(axis=0)
    sorted_info = sorted(zip(constraint_names, avg_viol, max_viol), key=lambda x: -x[2])
    for name, a, m in sorted_info[:20]:
        if m > 0:
            print(f"  - {name}: ort={a:.2f}, max={m:.2f}")

    best_idx = int(np.argmin(total_violation))
    print(f"\n➡ En az ihlalli çözüm idx={best_idx}, toplam ihlal={total_violation[best_idx]:.2f}")
    for n, v in zip(constraint_names, G[best_idx]):
        if v > 0:
            print(f"  - {n}: {v:.2f}")
    raise SystemExit()

feasible_idx = np.where(feasible)[0]
F_feas = F[feasible_idx]

f1 = F_feas[:, 0]
f2 = F_feas[:, 1]
f1n = (f1 - f1.min()) / (f1.max() - f1.min() + 1e-9)
f2n = (f2 - f2.min()) / (f2.max() - f2.min() + 1e-9)

score = 0.70 * f1n + 0.30 * f2n
best_local = int(np.argmin(score))
best_idx = int(feasible_idx[best_local])

best_x_opt = (np.asarray(X_res[best_idx]) > 0.5).astype(int)

selected_optional = optional_df[best_x_opt == 1].copy()
selected_all = pd.concat([mandatory_df.copy(), selected_optional], ignore_index=True)

monthly_capex_best = monthly_caps[best_idx]
monthly_it_best = monthly_its[best_idx]
monthly_nonit_best = monthly_nonits[best_idx]

benefit_total = -float(F[best_idx, 0])
risk_total = float(F[best_idx, 1])

print("\n✅ EN OPTIMAL (Fizibıl) SENARYO")
print(f"   -> Mandatory projeler zaten dahil: {len(mandatory_df)}")
print(f"   -> Seçilen Optional proje sayısı: {int(best_x_opt.sum())}")
print(f"   -> Toplam proje sayısı: {len(selected_all)}")
print(f"   -> Toplam Benefit: {benefit_total:.4f}")
print(f"   -> Toplam Risk: {risk_total:.4f}")
print(f"   -> Toplam CAPEX: {selected_all['capex'].sum():,.0f}")
print(f"   -> Toplam IT Effort: {selected_all['effort_it'].sum():,.0f}")
print(f"   -> Toplam Non-IT Effort: {selected_all['effort_nonit'].sum():,.0f}")


# ==========================================
# 9) EXCEL OUTPUT
# ==========================================
cols_to_show = [
    "Key", "Summary", "Function", "start_month", "start_year",
    "capex", "effort_it", "effort_nonit", "effort_total",
    "Final_Benefit_Score", "Final_Risk_Score", "strategic_score"
]
existing_cols = [c for c in cols_to_show if c in selected_all.columns]
sel_detail = selected_all[existing_cols].sort_values("Final_Benefit_Score", ascending=False)

weights_df = pd.DataFrame({
    "Feature_Name": feat_benefit + feat_risk,
    "Category": ["Benefit"] * len(feat_benefit) + ["Risk"] * len(feat_risk),
    "Calculated_Weight": np.concatenate([w_b, w_r])
})

monthly_plan_df = pd.DataFrame({
    "Month": months_name,
    "CAPEX_Limit": final_monthly_budgets,
    "CAPEX_Used": monthly_capex_best,
    "CAPEX_Remaining": final_monthly_budgets - monthly_capex_best,
    "IT_Limit": monthly_it_limits,
    "IT_Used": monthly_it_best,
    "IT_Remaining": monthly_it_limits - monthly_it_best,
    "NonIT_Limit": monthly_nonit_limits,
    "NonIT_Used": monthly_nonit_best,
    "NonIT_Remaining": monthly_nonit_limits - monthly_nonit_best
})

pareto_rows = []
for i in feasible_idx:
    xopt = (np.asarray(X_res[i]) > 0.5).astype(int)
    opt_sel = optional_df[xopt == 1]
    all_sel = pd.concat([mandatory_df, opt_sel], ignore_index=True)
    pareto_rows.append({
        "Scenario_ID": int(i) + 1,
        "Benefit(Max)": float(-F[i, 0]),
        "Risk(Min)": float(F[i, 1]),
        "Project_Count": int(len(all_sel)),
        "Mandatory_Count": int(len(mandatory_df)),
        "Optional_Selected": int(xopt.sum()),
        "Total_CAPEX": float(all_sel["capex"].sum()),
        "Total_IT": float(all_sel["effort_it"].sum()),
        "Total_NonIT": float(all_sel["effort_nonit"].sum())
    })
pareto_df = pd.DataFrame(pareto_rows).sort_values(["Risk(Min)", "Benefit(Max)"], ascending=[True, False])

with pd.ExcelWriter(EXCEL_OUT, engine="openpyxl") as writer:
    monthly_plan_df.to_excel(writer, sheet_name="Monthly_Plan_Usage", index=False)
    sel_detail.to_excel(writer, sheet_name="Best_Portfolio_List", index=False)
    pareto_df.to_excel(writer, sheet_name="Feasible_Pareto", index=False)
    weights_df.to_excel(writer, sheet_name="ML_Weights", index=False)

print(f"\n✅ Excel çıktı üretildi: {EXCEL_OUT}")


# ==========================================
# 10) GRAFİKLER
# ==========================================
plt.figure(figsize=(10, 6))
plt.scatter(F[:, 1], -F[:, 0], s=25, alpha=0.25, label="All Solutions")
plt.scatter(F[feasible_idx, 1], -F[feasible_idx, 0], s=35, alpha=0.75, label="Feasible")
plt.scatter([risk_total], [benefit_total], s=140, marker="*", label="OPTIMAL (Selected)")
plt.title("NSGA-II (Time-Phased, Mandatory Fixed): Risk vs Benefit")
plt.xlabel("Portfolio Risk (min)")
plt.ylabel("Portfolio Benefit (max)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(months_name, final_monthly_budgets, label="CAPEX Limit")
plt.plot(months_name, monthly_capex_best, label="CAPEX Used")
plt.xticks(rotation=35, ha="right")
plt.title("Monthly CAPEX: Limit vs Used (Optimal)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(months_name, monthly_it_limits, label="IT Limit (calibrated)")
plt.plot(months_name, monthly_it_best, label="IT Used")
plt.xticks(rotation=35, ha="right")
plt.title("Monthly IT Effort: Limit vs Used (Optimal)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(months_name, monthly_nonit_limits, label="Non-IT Limit (calibrated)")
plt.plot(months_name, monthly_nonit_best, label="Non-IT Used")
plt.xticks(rotation=35, ha="right")
plt.title("Monthly Non-IT Effort: Limit vs Used (Optimal)")
plt.grid(True, linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()

print("\n--- İşlem tamamlandı. ---\n")