"""Reads one results file, prints the tables and applies the rule from the README."""
import csv
import sys
from statistics import mean

SPEED, QUALITY = 1.5, 1.05
ORDER = ["odgi", "original", "original32", "reuse", "group", "group32", "group32r", "size32"]
OURS = ["reuse", "group", "group32", "group32r", "size32"]
BINS = ["<100", "<1k", "<10k", "<100k", "<1M", "<10M", "<100M", "more"]

runs = {}
for r in csv.DictReader(open(sys.argv[1])):
    runs.setdefault(r["variant"], []).append({k: float(v) for k, v in r.items() if k != "variant"})
names = [n for n in ORDER if n in runs]
missing = [n for n in ORDER if n not in runs and n not in ("group32r", "size32")]
if "odgi" not in runs and "original" not in runs:
    raise SystemExit("no results for ODGI's kernel, so there is no verdict")
if missing:
    print("NOT MEASURED:", ", ".join(missing))
base = "odgi" if "odgi" in runs else "original"


def avg(n, key):
    return mean(r[key] for r in runs[n])


print(f"{'kernel':<11}{'runs':>5}{'seconds':>10}{'speedup':>9}{'stress':>9}{'lowest':>9}{'highest':>9}{'change':>9}")
for n in names:
    s = [r["stress"] for r in runs[n]]
    print(f"{n:<11}{len(s):>5}{avg(n, 'seconds'):>10.3f}{avg(base, 'seconds') / avg(n, 'seconds'):>8.2f}x{mean(s):>9.4f}{min(s):>9.4f}{max(s):>9.4f}"
          f"{100 * (mean(s) / avg(base, 'stress') - 1):>+8.1f}%")
print(f"Averages over the runs. Speedup and change are against `{base}`.")
worst = max(r["stress_error"] / r["stress"] for rs in runs.values() for r in rs)
print(f"Largest measuring error of any stress value: {100 * worst:.1f}%")

if base == "odgi" and "original" in runs:
    t, e = avg("original", "seconds") / avg("odgi", "seconds") - 1, avg("original", "stress") / avg("odgi", "stress") - 1
    print(f"\nIs `original` a fair copy of ODGI's own code? time {100 * t:+.1f}%, stress {100 * e:+.1f}%")

print("\nMean error |layout distance - path distance| / path distance, by path distance in DNA letters")
used = [b for b in range(len(BINS)) if avg(base, f"abs{b}") > 0]
print(f"{'kernel':<11}" + "".join(f"{BINS[b]:>8}" for b in used))
for n in names:
    print(f"{n:<11}" + "".join(f"{avg(n, f'abs{b}'):>8.3f}" for b in used))

ok = [n for n in OURS if n in runs and avg(base, "seconds") / avg(n, "seconds") >= SPEED and avg(n, "stress") <= QUALITY * avg(base, "stress")]
print("\nVERDICT:", "CONTINUE" if ok else "STOP")
for n in ok:
    line = f"  - {n}: {avg(base, 'seconds') / avg(n, 'seconds'):.2f}x faster than ODGI's kernel"
    if n in ("group32", "group32r", "size32") and "original32" in runs:
        line += f", {avg('original32', 'seconds') / avg(n, 'seconds'):.2f}x faster than ODGI's kernel with 32-bit maths"
    print(line)
