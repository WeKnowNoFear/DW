import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

CSV = "data/seed42_test_probs.csv"
df = pd.read_csv(CSV)
y = df["label"].to_numpy()
p = df["prob_ai"].to_numpy()

humans = y == 0
ai = y == 1
print(f"Test: {len(y)} примеров, доля AI: {y.mean():.3f}")
print()


def metrics_at(t):
    pred = (p >= t).astype(int)
    return {
        "t": round(float(t), 3),
        "acc": accuracy_score(y, pred),
        "prec": precision_score(y, pred, zero_division=0),
        "rec": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        # две ключевые величины
        "FPR": (p[humans] >= t).mean(),  # доля человеческих, признанных AI
        "FNR": (p[ai] < t).mean(),  # доля AI, пропущенных как человек
        "n_ai_pred": int(pred.sum()),
    }


rows = [metrics_at(t) for t in np.arange(0.50, 1.0, 0.01)]
res = pd.DataFrame(rows)

pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 100)
print(res.to_string(index=False))

best = res.loc[res["mcc"].idxmax()]
print("\nОПТИМУМ ПО MCC:")
print(best.to_dict())

print("\nРАБОЧИЕ ТОЧКИ (макс. recall при заданном FPR):")
for fpr_target in [0.50, 0.30, 0.20, 0.10, 0.05]:
    ok = res[res["FPR"] <= fpr_target]
    if len(ok):
        pick = ok.iloc[0]  # минимальный t при выполнении ограничения = макс. recall
        print(
            f"FPR<={fpr_target:.2f}: t={pick['t']:.3f}, "
            f"recall={pick['rec']:.3f}, precision={pick['prec']:.3f}, "
            f"f1={pick['f1']:.3f}, mcc={pick['mcc']:.3f}"
        )

res.to_csv("threshold_scan_test.csv", index=False)
