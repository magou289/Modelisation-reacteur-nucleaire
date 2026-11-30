"""
Convert ENDF-6 neutron-induced fission yield files (MF=8, MT=454/459) to CSV.

In VS Code: set INPUT_PATH at the bottom and press Run, or import and call:

    from endf_nfy_to_csv import endf_nfy_to_csv
    endf_nfy_to_csv("data/nfy-092_U_235.endf")                      # one file
    endf_nfy_to_csv([path_235, path_236], outdir="out", drop_zero=True)

Outputs (in outdir, default "csv_out" next to the first input file):
    fission_yields.csv   one row per (target, energy, nuclide, isomer)
    mass_yields.csv      independent yields summed by mass number A

Units: yields and uncertainties are in PERCENT PER FISSION (independent yields
sum to 200 %, not 100 %). Uncertainties are absolute 1-sigma values.
Cumulative yields must not be summed over nuclides (chains are counted repeatedly).
Standard library only.
"""
import csv
import os
import re
from collections import defaultdict

ELEMENTS = (
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg "
    "Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split()

INDEPENDENT, CUMULATIVE = 454, 459
_num = re.compile(r"^\s*([+-]?\d*\.?\d+)([+-]\d+)\s*$")


def _endf_float(field):
    """ENDF drops the 'E': '2.05032-19' -> 2.05032e-19. Blank -> 0."""
    if not field.strip():
        return 0.0
    m = _num.match(field)
    return float(m.group(1) + "e" + m.group(2)) if m else float(field)


def _read_section(lines, mt):
    """Return {energy_eV: [(ZAFP, isomer, yield_fraction, unc_fraction), ...]}."""
    out, i = {}, 0
    while i < len(lines):
        line = lines[i]
        if len(line) >= 75 and line[70:72].strip() == "8" and line[72:75].strip() == str(mt):
            i += 1  # skip HEAD record
            while lines[i][72:75].strip() != "0":  # until SEND record (MT=0)
                energy = _endf_float(lines[i][0:11])
                n_values = int(lines[i][44:55])  # 4 values per nuclide
                n_rows = (n_values + 5) // 6
                vals = [
                    _endf_float(row[k * 11:(k + 1) * 11])
                    for row in lines[i + 1:i + 1 + n_rows]
                    for k in range(6)
                ]
                out[energy] = [tuple(vals[j:j + 4]) for j in range(0, n_values, 4)]
                i += 1 + n_rows
        else:
            i += 1
    return out


def _label(Z, A, state):
    suffix = {0: "", 1: "m", 2: "n"}.get(state, f"m{state}")
    return f"{ELEMENTS[Z]}-{A}{suffix}"


def _target_name(lines):
    za = int(round(_endf_float(lines[1][0:11])))
    return f"{ELEMENTS[za // 1000]}-{za % 1000}"


def endf_nfy_to_csv(input_paths, outdir=None, drop_zero=False):
    """
    Convert one or more ENDF fission-yield files to CSV.

    input_paths : str / PathLike, or list of them
    outdir      : output folder (default: "csv_out" next to the first input file)
    drop_zero   : omit rows where independent and cumulative yields are both 0

    Returns (fission_yields_csv_path, mass_yields_csv_path).
    """
    if isinstance(input_paths, (str, os.PathLike)):
        input_paths = [input_paths]
    input_paths = [os.fspath(p) for p in input_paths]
    for p in input_paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Input file not found: {p}")

    if outdir is None:
        outdir = os.path.join(os.path.dirname(os.path.abspath(input_paths[0])), "csv_out")
    os.makedirs(outdir, exist_ok=True)
    yields_path = os.path.join(outdir, "fission_yields.csv")
    mass_path = os.path.join(outdir, "mass_yields.csv")

    cols = ["target", "energy_eV", "Z", "A", "isomer", "element", "nuclide",
            "indep_yield_pct", "indep_unc_pct", "cum_yield_pct", "cum_unc_pct"]
    mass = defaultdict(lambda: defaultdict(float))  # (target, energy) -> {A: pct}
    n_rows = 0

    with open(yields_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for path in input_paths:
            with open(path) as f:
                lines = f.read().split("\n")
            tgt = _target_name(lines)
            ind = _read_section(lines, INDEPENDENT)
            cum = _read_section(lines, CUMULATIVE)
            if not ind and not cum:
                raise ValueError(f"No MF=8 MT=454/459 fission yield data found in {path}")
            for energy in sorted(set(ind) | set(cum)):
                table = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
                for za, st, y, dy in ind.get(energy, []):
                    table[(int(round(za)), int(round(st)))][0:2] = [y * 100, dy * 100]
                    mass[(tgt, energy)][int(round(za)) % 1000] += y * 100
                for za, st, y, dy in cum.get(energy, []):
                    table[(int(round(za)), int(round(st)))][2:4] = [y * 100, dy * 100]
                ordered = sorted(table.items(), key=lambda kv: (kv[0][0] % 1000, kv[0][0] // 1000, kv[0][1]))
                for (za, st), (iy, idy, cy, cdy) in ordered:
                    if drop_zero and iy == 0 and cy == 0:
                        continue
                    Z, A = za // 1000, za % 1000
                    w.writerow([tgt, f"{energy:g}", Z, A, st, ELEMENTS[Z], _label(Z, A, st),
                                f"{iy:.6g}", f"{idy:.6g}", f"{cy:.6g}", f"{cdy:.6g}"])
                    n_rows += 1

    keys = sorted(mass)
    all_A = sorted({a for k in keys for a in mass[k]})
    with open(mass_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["A"] + [f"{t}_{e:g}eV_pct" for t, e in keys])
        for a in all_A:
            w.writerow([a] + [f"{mass[k].get(a, 0.0):.6g}" for k in keys])

    print(f"Wrote {n_rows} rows -> {yields_path}")
    print(f"Wrote {len(all_A)} mass chains x {len(keys)} datasets -> {mass_path}")
    return yields_path, mass_path


if __name__ == "__main__":
    # ---- Edit this, then run the file (VS Code: Run Python File) ----
    BASE = r"C:\Users\poule\Downloads\ENDF-B-VIII.1"
    FOLDER = r"C:\Users\poule\OneDrive\Documents\Baccalauréat Mathématiques\A2026\Modélisation mathématique MAT-2420\Devoir2"
    NFY_DIR = os.path.join(BASE, "nfy-version.VIII.1")

    INPUT_PATH = [
        os.path.join(NFY_DIR, "nfy-092_U_235.endf"),
    ]
    OUTPUT_DIR = os.path.join(FOLDER, "csv_out")
    endf_nfy_to_csv(INPUT_PATH, OUTPUT_DIR, drop_zero=False)