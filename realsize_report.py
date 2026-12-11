"""Summarize realsize_bench.py JSONL outputs."""
import json
import sys
from collections import defaultdict

CLK = 0.9e9
a_path = sys.argv[1] if len(sys.argv) > 1 else "outputs/realsize_A.jsonl"
b_path = sys.argv[2] if len(sys.argv) > 2 else "outputs/realsize_B.jsonl"


def load(p):
    try:
        return [json.loads(l) for l in open(p) if l.strip()]
    except FileNotFoundError:
        return []


A = load(a_path)
B = load(b_path)
errs = [r for r in A + B if "error" in r]
for e in errs:
    print("ERROR", e)

print("=" * 110)
print("[A] single SwiGLU layer, K=D=5120, N=5120 (4096 padded), W=320, BF16  |  cycles @0.9 GHz")
base = {r["batch"]: r["cycles"] for r in A if "error" not in r and r["tp_degree"] == 1}
by_b = defaultdict(list)
for r in A:
    if "error" not in r and r["tp_degree"] > 1:
        by_b[r["batch"]].append(r)
for b in sorted(by_b):
    t1 = base.get(b)
    print(f"-- batch={b}  TP=1: {t1} cyc = {t1 / CLK * 1e6:.1f} us" if t1 else f"-- batch={b}")
    print(f"   {'TP':>3} {'link':>6} {'mode':>20} {'cycles':>9} {'compute':>9} {'exposed':>8} {'exp%':>6} "
          f"{'speedup':>8} {'eff':>6} {'us':>8} {'mxm%':>6} {'C2C KB/link':>11}")
    for r in sorted(by_b[b], key=lambda r: (r["tp_degree"], r["link"], r["allreduce_mode"])):
        sp = t1 / r["cycles"] if t1 else float("nan")
        print(f"   {r['tp_degree']:>3} {r['link']:>6} {r['allreduce_mode']:>20} {r['cycles']:>9} "
              f"{r['local_compute_cycles']:>9} {r['exposed_c2c_cycles']:>8} {r['exposed_c2c_pct']:>5.1f}% "
              f"{sp:>7.2f}x {100 * sp / r['tp_degree']:>5.0f}% {r['cycles'] / CLK * 1e6:>8.1f} "
              f"{r['avg_mxm_util_pct']:>5.1f}% {r['per_link_c2c_bytes'] / 1024:>11.1f}")

print("=" * 110)
print("[B] TP=4 vs PP=4, 4-layer SwiGLU stack (5120/5120), batch 1, BF16")
cell = {(r["kind"], r["M"], r["link"]): r for r in B if "error" not in r}
for link in ("orig", "real1", "glob1"):
    tp1, pp1 = cell.get(("tp", 1, link)), cell.get(("pp", 1, link))
    tp8, pp8 = cell.get(("tp", 8, link)), cell.get(("pp", 8, link))
    line = f"  {link:>6}"
    if tp1 and pp1:
        lt, lp = tp1["first_mb_latency_cycles"], pp1["first_mb_latency_cycles"]
        line += (f" | M=1 latency TP={lt:>8}c ({lt / CLK * 1e6:6.1f} us) PP={lp:>8}c ({lp / CLK * 1e6:6.1f} us)"
                 f" -> {'TP' if lt <= lp else 'PP'} x{max(lt, lp) / min(lt, lp):.2f}")
    if tp8 and pp8:
        ut, up = 8e6 / tp8["total_cycles"], 8e6 / pp8["total_cycles"]
        line += (f" | M=8 tput TP={ut:6.2f} PP={up:6.2f} tok/Mc ({ut * 0.9:5.2f}/{up * 0.9:5.2f} ktok/s)"
                 f" -> {'TP' if ut >= up else 'PP'} x{max(ut, up) / min(ut, up):.2f}")
    print(line)
print("  wall/rss:", [(k, round(v["wall_s"]), round(v["peak_rss_gb"], 1)) for k, v in sorted(cell.items())])
