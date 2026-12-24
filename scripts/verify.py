"""Checks, run inside ece-hdl: python3 scripts/verify.py lint|random|cnn|mutants|synth"""
import json, pathlib, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model"))
import golden as g
N = g.N
RTL = ["pe", "requant", "systolic_accel", "maxpool4"]


def save(name, data):
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data))


class Recorder:
    """Writes each operation as testbench stimulus and keeps the reference result."""
    def __init__(self, gaps=False):
        self.lines, self.expect, self.gaps = [], [], gaps

    @staticmethod
    def pack(rows):
        """(M, 8) int8 array -> 16-digit hex words, lane 0 in the low byte."""
        return [r[::-1].tobytes().hex() for r in np.asarray(rows).astype(np.int8)]

    def __call__(self, kind, *a):
        y = g.reference_op(kind, *a)
        if kind == "mm":
            ta, tb, bias, mult, shift, relu = a
            self.lines.append(f"1 {tb.shape[0]} {int(relu)} {int(self.gaps)}")
            self.lines += [f"{b} {m} {s}" for b, m, s in zip(bias, mult, shift)]
            self.lines += [f"{p} {q}" for p, q in zip(self.pack(ta.T), self.pack(tb))]
            self.expect += self.pack(y)
        else:
            x = a[0]
            self.lines.append(f"2 {len(x)}")
            self.lines += self.pack(x.reshape(-1, x.shape[2]))
            self.expect += self.pack(y)
        return y


def simulate(rec, d, sim, rtl=None):
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    (d / "ops.txt").write_text("\n".join(rec.lines + ["0"]) + "\n")
    src = [str(f) for f in rtl or [ROOT / f"rtl/{m}.sv" for m in RTL]] + [str(ROOT / "tb/tb_accel.sv")]
    if sim == "icarus":
        build, run = ["iverilog", "-g2012", "-o", "t.vvp", "-s", "tb_accel", *src], ["vvp", "-n", "t.vvp"]
    else:
        build = ["verilator", "--binary", "--timing", "-O3", "-Wno-fatal", "-Wno-lint", "-Wno-style", "-j", "3",
                 "--top-module", "tb_accel", *src]
        run = ["./obj_dir/Vtb_accel"]
    p = subprocess.run(build, cwd=d, capture_output=True, text=True)
    if p.returncode:
        sys.exit(p.stderr[-3000:])
    log = subprocess.run(run, cwd=d, capture_output=True, text=True, timeout=100).stdout
    got = (d / "out.txt").read_text().split()
    m = re.search(r"cycles=(\d+) macs=(\d+)", log)
    bad = sum(a != b for a, b in zip(got, rec.expect)) + abs(len(got) - len(rec.expect))
    return got, bad, (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def random_ops(rec, rng, count):
    full = lambda v, k: (np.full((N, k), v), np.full((k, N), v))
    one = (np.zeros(N, int), np.full(N, 1), np.full(N, 1))
    for a, b in ((-128, -128), (127, 127), (-128, 127)):          # extreme sums, both saturation ends
        ta, _ = full(a, 256); _, tb = full(b, 256)
        rec("mm", ta, tb, *one, False)
    ident = np.eye(N, dtype=int)                                    # exact passthrough of every rounding tie
    odd = np.arange(-32, 32).reshape(N, N)
    rec("mm", odd, ident, np.zeros(N, int), np.full(N, 1 << 15), np.full(N, 16), False)   # x / 2
    rec("mm", odd, ident, np.zeros(N, int), np.full(N, 1 << 15), np.full(N, 17), True)    # x / 4, ReLU
    for _ in range(count):
        k = int(rng.integers(1, 80))
        lo, hi = ((-128, 128), (-8, 8), (0, 128))[rng.integers(0, 3)]
        ta, tb = rng.integers(lo, hi, (N, k)), rng.integers(-128, 128, (k, N))
        spread = max(1.0, np.abs(ta @ tb).max() / rng.uniform(20, 400))
        ms = [g.fixed_point(float(rng.uniform(.5, 2) / spread)) for _ in range(N)]
        rec("mm", ta, tb, rng.integers(-2000, 2000, N), np.array([m for m, _ in ms]), np.array([s for _, s in ms]),
            bool(rng.integers(0, 2)))
        if rng.random() < .3:
            rec("pool", rng.integers(-128, 128, (int(rng.integers(1, 9)), 4, N)))
    return rec


def step_random():
    out = {}
    for sim in ("icarus", "verilator"):
        rec = random_ops(Recorder(gaps=True), np.random.default_rng(4), 150)
        _, bad, _ = simulate(rec, ROOT / f"build/random_{sim}", sim)
        out[sim] = {"result_rows": len(rec.expect), "mismatches": bad}
    vals = np.frombuffer(bytes.fromhex("".join(rec.expect)), np.int8)
    out["coverage"] = {"saturated_high": int((vals == 127).sum()), "saturated_low": int((vals == -128).sum()),
                       "zero": int((vals == 0).sum())}
    save("random", out)
    sys.exit(any(out[s]["mismatches"] for s in ("icarus", "verilator")) or not all(out["coverage"].values()))


def step_cnn():
    """All 360 held-out digits through the RTL. The logits are read back from the RTL output, not the model."""
    q = g.QuantModel()
    x, y = q.d["x_test"], q.d["y_test"]
    rec, pred_ref, tail = Recorder(), [], []
    for i in range(0, len(x), N):
        z = q.run(x[i:i+N], rec)
        pred_ref += list(z.argmax(1)); tail.append((len(rec.expect) - 2 * N, len(z)))
    got, bad, (cycles, macs) = simulate(rec, ROOT / "build/cnn", "verilator")
    row = lambda h: np.frombuffer(bytes.fromhex(h), np.int8)[::-1]
    pred = [int(np.concatenate([row(got[s + r]), row(got[s + N + r])[:2]]).argmax()) for s, n in tail for r in range(n)]
    ideal = len(x) * (64*9*8 + 16*72*16 + 64*10)
    save("cnn", {"images": len(x), "result_rows_compared": len(rec.expect), "mismatches": bad,
                 "accuracy_float": round(float(q.d["float_acc"]), 4), "accuracy_int8_model": round(float((np.array(pred_ref) == y).mean()), 4),
                 "accuracy_rtl": round(float((np.array(pred) == y).mean()), 4), "cycles_per_image": round(cycles / len(x)),
                 "multiplier_utilization": round(ideal / (cycles * N * N), 3)})
    sys.exit(bad or pred != pred_ref)


MUTANTS = {
    "unsigned_multiply": ("pe", "prod = a_in * b_in", "prod = $signed({1'b0, a_in}) * b_in"),
    "accumulator_not_restarted": ("pe", "(first_in ? 32'sd0 : acc)", "acc"),
    "no_rounding": ("requant", "s2 + half", "s2"),
    "no_high_saturation": ("requant", "if (s4 > 50'sd127)             y <= 8'sd127;", "if (1'b0) y <= 8'sd127;"),
    "relu_ignored": ("requant", "relu && s4 < 50'sd0", "1'b0"),
    "bias_dropped": ("requant", "hi_a + hi_b +", "hi_a +"),
    "drain_one_cycle_early": ("systolic_accel", "LW'(N - 2)", "LW'(N - 3)"),
    "gap_counted_as_beat": ("systolic_accel", "sk_in = {take,", "sk_in = {in_ready,"),
    "pool_unsigned_compare": ("maxpool4", "$signed(in_data[8*i +: 8]) > $signed(out_data[8*i +: 8])", "in_data[8*i +: 8] > out_data[8*i +: 8]"),
}


def step_mutants():
    rec = random_ops(Recorder(gaps=True), np.random.default_rng(5), 25)
    def one(item):
        name, (mod, old, new) = item
        text = (ROOT / f"rtl/{mod}.sv").read_text()
        assert text.count(old) == 1, name
        f = ROOT / f"build/mutrtl/{name}.sv"; f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text.replace(old, new))
        _, bad, _ = simulate(rec, ROOT / f"build/mut_{name}", "icarus", [f if m == mod else ROOT / f"rtl/{m}.sv" for m in RTL])
        return name, bad
    with ThreadPoolExecutor(3) as ex:
        res = dict(ex.map(one, MUTANTS.items()))
    save("mutants", {"rows": len(rec.expect), "wrong_rows": res})
    sys.exit(not all(res.values()))


def step_synth():
    """SKY130 typical-corner mapping and ideal-wire timing. Hierarchy is kept, so each PE is mapped once."""
    lib, b = "/libs/sky130hd_tt.lib", ROOT / "build/synth"
    b.mkdir(parents=True, exist_ok=True)
    (b / "abc.constr").write_text("set_driving_cell sky130_fd_sc_hd__buf_2\nset_load 0.02\n")   # turns on buffering
    src = " ".join(f"rtl/{m}.sv" for m in RTL if m != "maxpool4")
    p = subprocess.run(["yosys", "-q", "-p", f"read_verilog -sv {src}; synth -top systolic_accel; dfflibmap -liberty {lib}; "
                        f"abc -liberty {lib} -D 10000 -constr {b}/abc.constr; setundef -zero; opt_clean -purge; tee -o {b}/stat stat -liberty {lib}; "
                        f"write_verilog -noattr -simple-lhs {b}/net.v"], cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        sys.exit(p.stdout[-2000:] + p.stderr[-2000:])
    stat = (b / "stat").read_text()
    area = {n: float(a) for n, a in re.findall(r"Chip area for (?:top )?module '\\+([^']+)': +([\d.]+)", stat)}
    (b / "t.tcl").write_text(f"""read_liberty {lib}
read_verilog {b}/net.v
link_design systolic_accel
create_clock -name clk -period 10 [get_ports clk]
set_input_delay 2 -clock clk [get_ports {{in_valid in_last in_a* in_b* cfg_*}}]
# cfg_* is held from the first beat of a tile; its first use is at least 2N cycles later.
set_multicycle_path 2 -setup -from [get_ports cfg_*]
set_multicycle_path 1 -hold -from [get_ports cfg_*]
report_checks -path_delay max -format full -group_count 1
report_checks -path_delay min -format full -group_count 1
exit
""")
    out = subprocess.run(["sta", "-no_splash", "-exit", str(b / "t.tcl")], capture_output=True, text=True).stdout
    (b / "sta.log").write_text(out)
    # Keep the clk group only: reset recovery/removal paths are reported too and are not setup or hold.
    slack = {}
    for rep in out.split("Startpoint:")[1:]:
        if re.search(r"Path Group: clk\b", rep):
            slack[re.search(r"Path Type: (\w+)", rep).group(1)] = float(re.search(r"(-?[\d.]+)\s+slack", rep).group(1))
    total = float(re.findall(r"Chip area for .*?: +([\d.]+)", stat)[-1])
    pe = next(v for k, v in area.items() if k == "pe")
    f = 1e3 / (10 - slack['max'])
    save("synth", {"total_area_um2": round(total), "one_pe_um2": round(pe), "pe_array_share": round(64 * pe / total, 3),
                   "setup_slack_ns_at_100MHz": slack["max"], "hold_slack_ns": slack["min"], "fmax_mhz_ideal_wires": round(f),
                   "peak_gmac_per_s_at_100MHz": 6.4})
    sys.exit(min(slack.values()) < 0)


def step_lint():
    for top in ("systolic_accel", "maxpool4"):
        p = subprocess.run(["verilator", "--lint-only", "-Wall", "--top-module", top, *(f"rtl/{m}.sv" for m in RTL)],
                           cwd=ROOT, capture_output=True, text=True)
        if p.returncode:
            sys.exit(p.stderr)
    print("clean")


if __name__ == "__main__":
    {"lint": step_lint, "random": step_random, "cnn": step_cnn, "mutants": step_mutants, "synth": step_synth}[sys.argv[1]]()
