"""Reads the results of `run.sh why` and checks the prediction from the README."""
import csv
import sys
from statistics import mean

ROWS = [("size1", "1, every lane on its own"), ("scattered", "8, but steps far apart"), ("size2", "2"), ("size4", "4"),
        ("group32", "8 (Bluebell)"), ("size16", "16"), ("size32", "32, the whole warp")]
runs = {}
for r in csv.DictReader(open(sys.argv[1])):
    runs.setdefault(r["variant"], []).append((float(r["seconds"]), float(r["stress"])))
missing = [n for n, _ in ROWS if n not in runs]
if missing:
    raise SystemExit("not measured yet: " + ", ".join(missing))
time = {n: mean(s for s, _ in runs[n]) for n, _ in ROWS}
stress = {n: mean(q for _, q in runs[n]) for n, _ in ROWS}

print(f"{'lanes in a group':<26}{'runs':>5}{'seconds':>10}{'speedup':>9}{'stress':>9}{'change':>9}")
for n, label in ROWS:
    print(f"{label:<26}{len(runs[n]):>5}{time[n]:>10.2f}{time['size1'] / time[n]:>8.2f}x{stress[n]:>9.4f}{100 * (stress[n] / stress['size1'] - 1):>+8.1f}%")
print("Averages over the runs. Speedup and change are against groups of 1.")

saved = time["size1"] - time["group32"]
share = (time["scattered"] - time["group32"]) / saved if saved > 0 else 0
print(f"\nShare of the saved time that disappears when the cache lines are not shared: {100 * share:.0f}%")
print("PREDICTION:", "HOLDS" if share >= 0.8 else "FAILS", "(it needs at least 80%)")
