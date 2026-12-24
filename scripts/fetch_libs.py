"""Fetch the standard-cell timing libraries (synthesis, STA) and the SKY130 transistor models.

Sources: OpenROAD-flow-scripts; google/skywater-pdk-libs-sky130_fd_pr (Apache-2.0). Files are cached in third_party/lib (git-ignored) and
pinned by SHA-256 in scripts/libs.sha256, which is written the first time and enforced after.
"""
import gzip, hashlib, pathlib, urllib.request
ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD-flow-scripts/master/flow/platforms/"
LIBS = {
    "sky130hd_tt.lib": "sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib",
    "gf180_7t_tt5v0.lib": "gf180/lib/gf180mcu_fd_sc_mcu7t5v0__tt_025C_5v00.lib.gz",
    "gf180_7t_ss4v5.lib": "gf180/lib/gf180mcu_fd_sc_mcu7t5v0__ss_125C_4v50.lib.gz",
    "gf180_7t_ff5v5.lib": "gf180/lib/gf180mcu_fd_sc_mcu7t5v0__ff_n40C_5v50.lib.gz",
}
FET = "https://raw.githubusercontent.com/google/skywater-pdk-libs-sky130_fd_pr/main/"
def fet_models(corner):
    """One file per process corner with everything the 1.8 V transistors need, in the order of the PDK's own corner file."""
    c = "cells/{0}_01v8/sky130_fd_pr__{0}_01v8__{1}.spice"
    parts = ["models/parameters/lod.spice", c.format("nfet", "mismatch.corner"), c.format("pfet", "mismatch.corner"),
             c.format("nfet", corner + ".pm3"), c.format("pfet", corner + ".corner"), c.format("pfet", corner + ".pm3")]
    text = [urllib.request.urlopen(FET + p, timeout=60).read().decode() for p in parts]
    return "\n".join(l for t in text for l in t.splitlines() if not l.startswith(".include")).encode() + b"\n"
def main():
    out = ROOT / "third_party/lib"; out.mkdir(parents=True, exist_ok=True)
    pin = ROOT / "scripts/libs.sha256"
    pins = dict(l.split()[::-1] for l in pin.read_text().splitlines()) if pin.exists() else {}
    for name, url in {**LIBS, **{f"sky130_fets_{c}.spice": c for c in ("tt", "ss", "ff", "sf", "fs")}}.items():
        f = out / name
        if not f.exists() and name.startswith("sky130_fets"):
            f.write_bytes(fet_models(url))
        elif not f.exists():
            raw = urllib.request.urlopen(BASE + url, timeout=60).read()
            f.write_bytes(gzip.decompress(raw) if url.endswith(".gz") else raw)
        h = hashlib.sha256(f.read_bytes()).hexdigest()
        if pins.setdefault(name, h) != h:
            raise SystemExit(f"checksum mismatch for {name}: {h}")
        print(name, f.stat().st_size, h[:16])
    pin.write_text("".join(f"{h} {n}\n" for n, h in pins.items()), newline="\n")
if __name__ == "__main__":
    main()
