"""
Convert ENDF/B-VIII.1 decay and neutron sublibraries to CSV (with MF=2 resonance parameters).

In VS Code: edit the paths in the __main__ block at the bottom and press Run, or:

    from parser3 import decay_to_csv, neutron_to_csv, load_endf, xs_at
    decay_to_csv(r"...\\decay-version.VIII.1", outdir=r"...\\csv_out")
    neutron_to_csv(r"...\\neutrons-version.VIII.1", outdir=r"...\\csv_out", mts=(1, 2, 18, 102))

    d = load_endf(r"...\\n-054_Xe_135.endf")
    xs_at(d, 102, 0.0253)        # capture at 0.0253 eV = MF3 background + resonance part

Files are identified from their CONTENT (ZA / isomer fields), not their file names.

DECAY outputs
    decay_nuclides.csv, decay_transitions.csv   (see earlier version)

NEUTRON outputs
    neutron_xs_mf3.csv        pointwise MF=3 cross sections (barns) for the chosen MTs
    neutron_summary.csv       one row per nuclide: flags, MF3 values and RECONSTRUCTED
                              capture/fission at 0.0253 eV (SLBW/MLBW nuclides)
    neutron_resonances.csv    every resolved resonance: Er, J, widths (eV) per range and L
    neutron_res_ranges.csv    each energy range: formalism, bounds, spin, radius, status
    neutron_nubar.csv         neutrons per fission (total / prompt / delayed) vs energy (MF=1)
    neutron_delayed_groups.csv  delayed-neutron group decay constants (MF=1, MT=455)

MF=2 support
    Parsed in full : resolved SLBW (LRF=1), MLBW (LRF=2), Reich-Moore (LRF=3)
    Identified only: R-matrix LRF=7, Adler-Adler LRF=4, unresolved ranges (status column)
    Reconstruction (capture, fission): SLBW and MLBW only. Elastic/total are NOT
    reconstructed, and Reich-Moore / R-matrix nuclides (U-235, U-238, Pu-239, ...) are
    left blank with an explanatory note.

MF=1 neutron multiplicity (MT 452, 455, 456) is read for fissile nuclides. Group ABUNDANCES
are only available here when the file uses LDG=2; otherwise they live in MF=5/MT=455 and are NOT
parsed (the abundance column is left blank).

Standard library only.
"""
import bisect
import csv
import math
import os

ELEMENTS = (
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg "
    "Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split()

THERMAL_EV = 0.0253

# ----------------------------------------------------------------------------
# Low-level ENDF helpers
# ----------------------------------------------------------------------------


def efloat(s):
    """ENDF drops the 'E': '2.05032-19' -> 2.05032e-19. Blank -> 0."""
    s = s.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        i = max(s.rfind("+"), s.rfind("-"))
        return float(s[:i] + "e" + s[i:])


def eint(s):
    return int(round(efloat(s)))


def fields(line):
    return [efloat(line[k * 11:(k + 1) * 11]) for k in range(6)]


def cont(line):
    """CONT record -> (C1, C2, L1, L2, N1, N2)."""
    v = fields(line)
    return v[0], v[1], int(round(v[2])), int(round(v[3])), int(round(v[4])), int(round(v[5]))


def read_lines(path):
    with open(path, encoding="latin-1") as f:
        return [ln.rstrip("\r\n").ljust(80) for ln in f]


def index_sections(lines):
    """{(MF, MT): (first_line, end_line_exclusive)}; the SEND record is excluded."""
    idx, key, start = {}, None, 0
    for n, ln in enumerate(lines):
        try:
            k = (int(ln[70:72]), int(ln[72:75]))
        except ValueError:
            k = None
        if k and k[0] > 0 and k[1] > 0:
            if k != key:
                if key is not None:
                    idx.setdefault(key, (start, n))
                key, start = k, n
        elif key is not None:
            idx.setdefault(key, (start, n))
            key = None
    if key is not None:
        idx.setdefault(key, (start, len(lines)))
    return idx


def iso_suffix(state):
    return {0: "", 1: "m", 2: "n"}.get(state, f"m{state}")


def nuclide_label(Z, A, state):
    sym = ELEMENTS[Z] if 0 <= Z < len(ELEMENTS) else f"Z{Z}"
    return f"{sym}-{A}{iso_suffix(state)}"


def find_files(folder):
    out = []
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.lower().endswith((".endf", ".dat", ".txt")) or "." not in fn:
                out.append(os.path.join(root, fn))
    return sorted(out)


# ----------------------------------------------------------------------------
# DECAY  (MF=8, MT=457)
# ----------------------------------------------------------------------------

# RTYP digit -> (name, dZ, dA). The integer part is the primary decay type, any digits
# after the decimal point are secondary emissions (1.5 = beta- then neutron, 1.55 = 2n).
RTYP = {
    0: ("gamma", 0, 0), 1: ("beta-", 1, 0), 2: ("EC/beta+", -1, 0), 3: ("IT", 0, 0),
    4: ("alpha", -2, -4), 5: ("n", 0, -1), 6: ("SF", None, None), 7: ("p", -1, -1),
    8: ("e-", 0, 0), 9: ("xray", 0, 0), 10: ("unknown", None, None),
}


def decode_rtyp(rtyp, Z, A):
    """-> (mode_label, daughter_Z, daughter_A, n_neutrons_emitted); daughter None if undefined."""
    s = f"{rtyp:.6f}".rstrip("0")
    ip, _, dp = s.partition(".")
    digits = [int(ip)] + [int(c) for c in dp]
    label = "+".join(RTYP.get(d, (f"type{d}",))[0] for d in digits)
    n_neutrons = sum(1 for d in digits if d == 5)
    dZ, dA, ok = Z, A, True
    for d in digits:
        info = RTYP.get(d)
        if info is None or info[1] is None:
            ok = False
            break
        dZ, dA = dZ + info[1], dA + info[2]
    return label, (dZ if ok else None), (dA if ok else None), n_neutrons


def parse_decay_file(path):
    lines = read_lines(path)
    idx = index_sections(lines)
    if (8, 457) not in idx:
        return None
    a, b = idx[(8, 457)]
    sec = lines[a:b]
    ZA, _, LIS, LISO, NST, NSP = cont(sec[0])
    ZA = int(round(ZA))
    Z, A = ZA // 1000, ZA % 1000
    hl = dhl = 0.0
    spin = par = None
    modes = []
    if len(sec) > 1:
        c2 = cont(sec[1])
        hl, dhl, nc = c2[0], c2[1], c2[4]
        i = 2 + (nc + 5) // 6
        if i < len(sec):
            try:
                c3 = cont(sec[i])
                spin, par, n3 = c3[0], c3[1], c3[4]
                vals = [v for ln in sec[i + 1:i + 1 + (n3 + 5) // 6] for v in fields(ln)][:n3]
                if NST == 0:
                    modes = [tuple(vals[j:j + 6]) for j in range(0, len(vals) - 5, 6)]
            except (ValueError, IndexError):
                modes = []
    stable = (NST == 1) or hl <= 0
    lam = math.log(2) / hl if hl > 0 else 0.0
    parent = nuclide_label(Z, A, LISO)
    nuc_row = {
        "nuclide": parent, "ZA": ZA, "Z": Z, "A": A, "isomer": LISO, "stable": int(stable),
        "half_life_s": hl, "half_life_unc_s": dhl, "decay_const_per_s": lam,
        "spin": spin, "parity": par, "n_modes": len(modes),
    }
    trans = []
    for rtyp, rfs, q, dq, br, dbr in modes:
        label, dZ, dA, nn = decode_rtyp(rtyp, Z, A)
        rfs = int(round(rfs))
        trans.append({
            "parent": parent, "parent_Z": Z, "parent_A": A, "parent_isomer": LISO,
            "rtyp": f"{rtyp:g}", "mode": label,
            "daughter": nuclide_label(dZ, dA, rfs) if dZ is not None else "",
            "daughter_Z": "" if dZ is None else dZ, "daughter_A": "" if dA is None else dA,
            "daughter_isomer": rfs if dZ is not None else "",
            "Q_eV": q, "branching_ratio": br, "branching_unc": dbr,
            "partial_decay_const_per_s": lam * br, "neutrons_emitted": nn,
        })
    return nuc_row, trans


def decay_to_csv(folder, outdir=None):
    """Parse every decay file in `folder` (recursively). Returns the two CSV paths."""
    outdir = outdir or os.path.join(folder, "csv_out")
    os.makedirs(outdir, exist_ok=True)
    files = find_files(folder)
    if not files:
        raise FileNotFoundError(f"No files found in {folder}")
    nuc_cols = ["nuclide", "ZA", "Z", "A", "isomer", "stable", "half_life_s", "half_life_unc_s",
                "decay_const_per_s", "spin", "parity", "n_modes"]
    tr_cols = ["parent", "parent_Z", "parent_A", "parent_isomer", "rtyp", "mode", "daughter",
               "daughter_Z", "daughter_A", "daughter_isomer", "Q_eV", "branching_ratio",
               "branching_unc", "partial_decay_const_per_s", "neutrons_emitted"]
    p_nuc = os.path.join(outdir, "decay_nuclides.csv")
    p_tr = os.path.join(outdir, "decay_transitions.csv")
    n_ok = n_skip = n_tr = 0
    errors, skipped = [], []
    with open(p_nuc, "w", newline="", encoding="utf-8") as f1, \
            open(p_tr, "w", newline="", encoding="utf-8") as f2:
        w1 = csv.DictWriter(f1, nuc_cols)
        w2 = csv.DictWriter(f2, tr_cols)
        w1.writeheader()
        w2.writeheader()
        for k, path in enumerate(files, 1):
            try:
                res = parse_decay_file(path)
            except Exception as e:  # keep going, report at the end
                errors.append((os.path.basename(path), repr(e)))
                continue
            if res is None:
                n_skip += 1
                skipped.append(path)
                continue
            row, trans = res
            w1.writerow(row)
            w2.writerows(trans)
            n_ok += 1
            n_tr += len(trans)
            if k % 500 == 0:
                print(f"  decay: {k}/{len(files)} files")
    print(f"Decay: {n_ok} nuclides, {n_tr} transitions ({n_skip} files without MF8/MT457, "
          f"{len(errors)} errors) -> {outdir}")
    for name, err in errors[:5]:
        print("   error:", name, err)
    for path in skipped:
        print("   skipped (no MF8/MT457 section):", path)
    return p_nuc, p_tr


# ----------------------------------------------------------------------------
# NEUTRON  (MF=3 cross sections, MF=1/2 flags)
# ----------------------------------------------------------------------------

REACTIONS = {
    1: "total", 2: "elastic", 3: "nonelastic", 4: "inelastic", 16: "(n,2n)", 17: "(n,3n)",
    18: "fission", 19: "fission_1st", 20: "fission_2nd", 21: "fission_3rd", 22: "(n,n+a)",
    28: "(n,n+p)", 102: "(n,gamma)", 103: "(n,p)", 104: "(n,d)", 105: "(n,t)",
    106: "(n,3He)", 107: "(n,alpha)", 91: "inelastic_cont",
}
DEFAULT_MTS = (1, 2, 18, 102)


def reaction_name(mt):
    if 51 <= mt <= 90:
        return f"inelastic_level_{mt - 50}"
    return REACTIONS.get(mt, f"MT{mt}")


def parse_tab1(sec, start):
    """TAB1 record starting at sec[start] -> (x, y, law_per_segment)."""
    c = cont(sec[start])
    nr, npts = c[4], c[5]
    ni = (nr + 2) // 3
    iv = [v for ln in sec[start + 1:start + 1 + ni] for v in fields(ln)][:2 * nr]
    nbt = [int(round(v)) for v in iv[0::2]]
    law = [int(round(v)) for v in iv[1::2]]
    nd = (npts + 2) // 3
    dv = [v for ln in sec[start + 1 + ni:start + 1 + ni + nd] for v in fields(ln)][:2 * npts]
    x, y = dv[0::2], dv[1::2]
    seg = []
    for j in range(npts - 1):
        r = next((k for k, nb in enumerate(nbt) if nb >= j + 2), len(nbt) - 1)
        seg.append(law[r])
    return x, y, seg


def interp_at(E, x, y, seg):
    """Evaluate a tabulated function at E using ENDF interpolation laws. None if out of range."""
    if not x or E < x[0] or E > x[-1]:
        return None
    j = min(bisect.bisect_right(x, E) - 1, len(x) - 2)
    if j < 0:
        return y[0]
    x0, x1, y0, y1 = x[j], x[j + 1], y[j], y[j + 1]
    if x1 == x0:
        return y1
    law = seg[j]
    lin = y0 + (y1 - y0) * (E - x0) / (x1 - x0)
    if law == 1:
        return y0
    if law == 3 and x0 > 0 and E > 0:
        return y0 + (y1 - y0) * math.log(E / x0) / math.log(x1 / x0)
    if law == 4 and y0 > 0 and y1 > 0:
        return math.exp(math.log(y0) + (math.log(y1) - math.log(y0)) * (E - x0) / (x1 - x0))
    if law == 5 and y0 > 0 and y1 > 0 and x0 > 0 and E > 0:
        return math.exp(math.log(y0) + (math.log(y1) - math.log(y0)) * math.log(E / x0) / math.log(x1 / x0))
    return lin  # law 2, or a fallback for logs of non-positive values


# ----------------------------------------------------------------------------
# MF=2 RESONANCE PARAMETERS  (resolved SLBW / MLBW / Reich-Moore headers + data)
# ----------------------------------------------------------------------------

FORMALISM = {0: "none", 1: "SLBW", 2: "MLBW", 3: "Reich-Moore", 4: "Adler-Adler", 7: "R-matrix limited"}


def tab1_nlines(sec, start):
    """Number of lines occupied by the TAB1 record starting at sec[start]."""
    c = cont(sec[start])
    return 1 + (c[4] + 2) // 3 + (c[5] + 2) // 3


def read_list(sec, p):
    """LIST record at sec[p] -> (CONT tuple, values, next position)."""
    c = cont(sec[p])
    n = c[4]
    rows = (n + 5) // 6
    vals = [v for ln in sec[p + 1:p + 1 + rows] for v in fields(ln)][:n]
    return c, vals, p + 1 + rows


def parse_mf2(sec):
    """
    Parse MF=2/MT=151 (lines of that section only).

    Resolved ranges with LRF = 1 (SLBW), 2 (MLBW) and 3 (Reich-Moore) are read in full.
    LRF = 4 and 7 (resolved) and LRU = 2 (unresolved) ranges are only identified: their
    header is stored with a status message and reading stops there (those ranges are
    always last or unsupported, and nothing after them is needed).

    Returns {"AWR", "NIS", "status", "ranges": [range dict, ...]}; each range dict has
    EL, EH, LRU, LRF, NRO, NAPS, SPI, AP, AP_table, blocks, status, where blocks is a list of
    {"L", "AWRI", "X" (QX, or APL for Reich-Moore), "LRX", "res"} and res holds
      SLBW/MLBW rows: (ER, AJ, GT, GN, GG, GF)
      Reich-Moore   : (ER, AJ, GN, GG, GFA, GFB)      [all in eV]
    """
    p = 0
    _, AWR, _, _, NIS, _ = cont(sec[p])
    p += 1
    out = {"AWR": AWR, "NIS": NIS, "status": "ok" if NIS == 1 else "NIS>1: only first isotope read",
           "ranges": []}
    _, _, _, _, NER, _ = cont(sec[p])  # isotope CONT: ZAI, ABN, 0, LFW, NER, 0
    p += 1
    for ir in range(NER):
        EL, EH, LRU, LRF, NRO, NAPS = cont(sec[p])
        p += 1
        rng = {"index": ir + 1, "EL": EL, "EH": EH, "LRU": LRU, "LRF": LRF, "NRO": NRO,
               "NAPS": NAPS, "SPI": None, "AP": None, "AP_table": None, "blocks": [], "status": "ok"}
        out["ranges"].append(rng)
        if LRU == 2:
            rng["status"] = "unresolved range: parameters not parsed"
            break
        if LRU == 1 and LRF not in (1, 2, 3):
            rng["status"] = f"LRF={LRF} ({FORMALISM.get(LRF, '?')}) not parsed"
            break
        if NRO != 0:                       # energy-dependent scattering radius AP(E)
            rng["AP_table"] = parse_tab1(sec, p)
            p += tab1_nlines(sec, p)
        c = cont(sec[p])                   # SPI, AP, (LAD), 0, NLS, (NLSC)
        p += 1
        rng["SPI"], rng["AP"], NLS = c[0], c[1], c[4]
        for _ in range(NLS):
            cb, vals, p = read_list(sec, p)   # AWRI, QX|APL, L, LRX, 6*NRS, NRS
            res = [tuple(vals[j:j + 6]) for j in range(0, len(vals) - 5, 6)]
            rng["blocks"].append({"L": cb[2], "AWRI": cb[0], "X": cb[1], "LRX": cb[3], "res": res})
    return out


# ----------------------------------------------------------------------------
# Resonance reconstruction (SLBW / MLBW capture and fission only)
# ----------------------------------------------------------------------------

_K = 2.196771e-3   # wave-number constant: k [1e12 cm^-1] = _K * A/(A+1) * sqrt(E[eV])


def _pen_shift(l, rho):
    """Penetrability P_l and shift factor S_l (ENDF-6 manual), l = 0..3."""
    r2 = rho * rho
    if l == 0:
        return rho, 0.0
    if l == 1:
        d = 1.0 + r2
        return rho * r2 / d, -1.0 / d
    if l == 2:
        d = 9.0 + 3.0 * r2 + r2 * r2
        return rho ** 5 / d, -(18.0 + 3.0 * r2) / d
    if l == 3:
        d = 225.0 + 45.0 * r2 + 6.0 * r2 * r2 + r2 ** 3
        return rho ** 7 / d, -(675.0 + 90.0 * r2 + 6.0 * r2 * r2) / d
    raise NotImplementedError(f"orbital angular momentum l={l} > 3")


def _radius(rng, blk, E):
    """Channel radius [1e-12 cm] for penetrability/shift (NAPS=0: formula, NAPS=1: AP)."""
    if rng["NAPS"] == 0:
        return 0.123 * blk["AWRI"] ** (1.0 / 3.0) + 0.08
    ap = rng["AP"]
    if rng["AP_table"] is not None:
        v = interp_at(E, *rng["AP_table"])
        ap = ap if v is None else v
    return ap


def _blw_xs(rng, E):
    """Resonance-part (n,gamma) and (n,f) cross sections in barns for one SLBW/MLBW range."""
    I = rng["SPI"]
    cap = fis = 0.0
    for blk in rng["blocks"]:
        l, AWRI = blk["L"], blk["AWRI"]
        kfac = _K * AWRI / (AWRI + 1.0)
        k = kfac * math.sqrt(E)
        P, S = _pen_shift(l, k * _radius(rng, blk, E))
        pik2 = math.pi / (k * k)              # barns
        for Er, J, GT, GN, GG, GF in blk["res"]:
            aEr = abs(Er)
            Pr, Sr = _pen_shift(l, kfac * math.sqrt(aEr) * _radius(rng, blk, aEr))
            if Pr == 0.0:
                continue
            gn = GN * P / Pr                              # energy-dependent neutron width
            Er_shift = Er + (Sr - S) / (2.0 * Pr) * GN    # shifted resonance energy
            G = gn + (GT - GN)                            # total width (gamma+fission+other constant)
            g = (2.0 * J + 1.0) / (2.0 * (2.0 * I + 1.0))
            den = (E - Er_shift) ** 2 + 0.25 * G * G
            cap += pik2 * g * gn * GG / den
            fis += pik2 * g * gn * GF / den
    return cap, fis


def mf2_xs(mf2, E):
    """
    Resonance contribution (capture, fission) in barns at energy E [eV].
    Raises NotImplementedError if E lies in a range that is not SLBW/MLBW (e.g. Reich-Moore).
    """
    for rng in mf2["ranges"]:
        if rng["EL"] <= E <= rng["EH"]:
            if rng["LRU"] == 0:
                return 0.0, 0.0
            if rng["LRU"] == 1 and rng["LRF"] in (1, 2) and rng["status"] == "ok":
                return _blw_xs(rng, E)
            raise NotImplementedError(
                f"E={E:g} eV is in a {rng['status'] if rng['status'] != 'ok' else FORMALISM.get(rng['LRF'])} range")
    return 0.0, 0.0


# ----------------------------------------------------------------------------
# MF=1 neutron multiplicity: nu-bar total (MT452), delayed (MT455), prompt (MT456)
# ----------------------------------------------------------------------------

def parse_nu(sec):
    """MT=452 / MT=456: HEAD [ZA, AWR, 0, LNU, 0, 0] then TAB1 (LNU=2) or LIST (LNU=1)."""
    LNU = cont(sec[0])[3]
    if LNU == 2:
        return {"LNU": 2, "table": parse_tab1(sec, 1)}
    if LNU == 1:
        _, vals, _ = read_list(sec, 1)
        return {"LNU": 1, "coeffs": vals}
    raise ValueError(f"unknown LNU={LNU}")


def parse_mf1_455(sec):
    """
    MT=455: HEAD [ZA, AWR, LDG, LNU, 0, 0]; time-constant section (LDG >= 0); yield (LNU).
      LDG=0 : LIST of NNF energy-independent decay constants (abundances are in MF5)
      LDG=1 : TAB2 + one LIST of decay constants per energy
      LDG=2 : TAB2 + one LIST of (decay constant, abundance) pairs per energy
    Returns {"LDG", "LNU", "groups": [(E or None, [(lambda, alpha or None), ...]), ...], "yield": {...}}
    """
    _, _, LDG, LNU, _, _ = cont(sec[0])
    p = 1
    groups = []
    if LDG == 0:
        _, vals, p = read_list(sec, p)
        groups.append((None, [(v, None) for v in vals]))
    elif LDG in (1, 2):
        c = cont(sec[p])                      # TAB2: [0, 0, 0, 0, NR, NE]
        nr, ne = c[4], c[5]
        p += 1 + (nr + 2) // 3
        for _ in range(ne):
            cb, vals, p = read_list(sec, p)   # [0, E, 0, 0, NNF or 2*NNF, 0]
            if LDG == 1:
                pairs = [(v, None) for v in vals]
            else:
                pairs = [(vals[i], vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
            groups.append((cb[1], pairs))
    elif LDG != -1:
        raise ValueError(f"unknown LDG={LDG}")
    if LNU == 2:
        yld = {"LNU": 2, "table": parse_tab1(sec, p)}
    elif LNU == 1:
        _, vals, _ = read_list(sec, p)
        yld = {"LNU": 1, "coeffs": vals}
    else:
        raise ValueError(f"unknown LNU={LNU}")
    return {"LDG": LDG, "LNU": LNU, "groups": groups, "yield": yld}


def nu_at(entry, E):
    """Evaluate a parsed nu-bar entry (MT452/456, or the MT455 dict) at energy E [eV]; None if outside."""
    if entry is None or "error" in entry:
        return None
    y = entry["yield"] if "yield" in entry else entry
    if y["LNU"] == 1:
        return sum(c * E ** n for n, c in enumerate(y["coeffs"]))
    return interp_at(E, *y["table"])


# ----------------------------------------------------------------------------
# Whole-file loader and cross-section evaluation (MF=1, 2, 3)
# ----------------------------------------------------------------------------

def load_endf(path, mts=DEFAULT_MTS):
    """
    Read one neutron file. Returns None if it has no MF=3 data, else a dict:
      nuclide, ZA, Z, A, isomer, LRP, mf2 (parse_mf2 result or None), mf2_error, nu (MF1 multiplicity),
      mf3 {MT: (x, y, interpolation_laws)} for the requested MTs (mts="all" for all),
      mf3_mts (all MTs present).
    """
    lines = read_lines(path)
    idx = index_sections(lines)
    mf3_all = sorted(mt for (mf, mt) in idx if mf == 3)
    if not mf3_all:
        return None
    LRP, LISO, ZA = None, 0, None
    if (1, 451) in idx:
        a, b = idx[(1, 451)]
        h = cont(lines[a])
        ZA, LRP = int(round(h[0])), h[2]
        if b - a > 1:
            LISO = cont(lines[a + 1])[3]
    if ZA is None:
        ZA = int(round(cont(lines[idx[(3, mf3_all[0])][0]])[0]))
    Z, A = ZA // 1000, ZA % 1000
    mf2, mf2_error = None, ""
    if (2, 151) in idx:
        a, b = idx[(2, 151)]
        try:
            mf2 = parse_mf2(lines[a:b])
        except Exception as e:           # keep MF3 usable even if MF2 parsing fails
            mf2_error = repr(e)
    nu = {}
    for mt, name in ((452, "total"), (455, "delayed"), (456, "prompt")):
        if (1, mt) in idx:
            a, b = idx[(1, mt)]
            try:
                nu[name] = parse_mf1_455(lines[a:b]) if mt == 455 else parse_nu(lines[a:b])
            except Exception as e:
                nu[name] = {"error": repr(e)}
    want = mf3_all if mts == "all" else [mt for mt in mf3_all if mt in set(mts) | {1, 2, 18, 102}]
    mf3 = {}
    for mt in want:
        a, b = idx[(3, mt)]
        mf3[mt] = parse_tab1(lines[a:b], 1)
    return {"nuclide": nuclide_label(Z, A, LISO), "ZA": ZA, "Z": Z, "A": A, "isomer": LISO,
            "LRP": LRP, "mf2": mf2, "mf2_error": mf2_error, "mf3": mf3, "mf3_mts": mf3_all, "nu": nu,
            "file": os.path.basename(path)}


def xs_at(data, mt, E):
    """
    Cross section (barns) = MF=3 table value + resonance part, at energy E [eV].
    The resonance part is added for MT=18 (fission) and MT=102 (capture) only, and only for
    SLBW/MLBW ranges. For other MTs the MF=3 value alone is returned (incomplete if the
    nuclide has resonances). Raises NotImplementedError for Reich-Moore / R-matrix ranges
    and ValueError when E is outside the MF=3 table.
    """
    if mt not in data["mf3"]:
        raise KeyError(f"MT={mt} not loaded for {data['nuclide']}")
    bg = interp_at(E, *data["mf3"][mt])
    if bg is None:
        raise ValueError(f"E={E:g} eV outside the MF=3 table of MT={mt}")
    if mt in (18, 102) and data["mf2"] is not None:
        cap, fis = mf2_xs(data["mf2"], E)
        bg += cap if mt == 102 else fis
    return bg


# ----------------------------------------------------------------------------
# CSV production
# ----------------------------------------------------------------------------

def parse_neutron_file(path, mts, emax=None):
    """-> (summary_row, xs_rows, resonance_rows, range_rows, nubar_rows, group_rows) or None if no MF=3."""
    data = load_endf(path, mts)
    if data is None:
        return None
    nuc, ZA, LISO, LRP, mf2 = data["nuclide"], data["ZA"], data["isomer"], data["LRP"], data["mf2"]

    xs_rows = []
    for mt in sorted(data["mf3"]):
        if mts != "all" and mt not in mts:
            continue
        x, y, seg = data["mf3"][mt]
        for j, (e, s) in enumerate(zip(x, y)):
            if emax is not None and e > emax:
                break
            xs_rows.append({"nuclide": nuc, "ZA": ZA, "isomer": LISO, "MT": mt,
                            "reaction": reaction_name(mt), "energy_eV": f"{e:.9g}",
                            "xs_barns": f"{s:.9g}",
                            "interp_to_next": seg[j] if j < len(seg) else ""})

    res_rows, range_rows, n_res = [], [], 0
    if mf2:
        for rng in mf2["ranges"]:
            form = FORMALISM.get(rng["LRF"], "?") if rng["LRU"] == 1 else (
                "unresolved" if rng["LRU"] == 2 else "scattering radius only")
            nr = sum(len(b["res"]) for b in rng["blocks"])
            n_res += nr
            range_rows.append({"nuclide": nuc, "range": rng["index"], "EL_eV": rng["EL"],
                               "EH_eV": rng["EH"], "LRU": rng["LRU"], "LRF": rng["LRF"],
                               "formalism": form, "NRO": rng["NRO"], "NAPS": rng["NAPS"],
                               "SPI": rng["SPI"] if rng["SPI"] is not None else "",
                               "AP": rng["AP"] if rng["AP"] is not None else "",
                               "n_L": len(rng["blocks"]), "n_resonances": nr,
                               "status": rng["status"]})
            for blk in rng["blocks"]:
                for r in blk["res"]:
                    if rng["LRF"] == 3:      # Reich-Moore: ER, AJ, GN, GG, GFA, GFB
                        Er, J, GN, GG, GFA, GFB = r
                        GT, GF, GF2 = "", GFA, GFB
                    else:                    # SLBW/MLBW: ER, AJ, GT, GN, GG, GF
                        Er, J, GT, GN, GG, GF = r
                        GF2 = ""
                    res_rows.append({"nuclide": nuc, "range": rng["index"], "formalism": form,
                                     "L": blk["L"], "AWRI": blk["AWRI"], "SPI": rng["SPI"],
                                     "AP": rng["AP"], "NAPS": rng["NAPS"], "Er_eV": Er, "J": J,
                                     "GT_eV": GT, "GN_eV": GN, "GG_eV": GG,
                                     "GF_eV(GFA for RM)": GF, "GFB_eV(RM only)": GF2})

    def mf3_th(mt):
        if mt not in data["mf3"]:
            return ""
        v = interp_at(THERMAL_EV, *data["mf3"][mt])
        return "" if v is None else f"{v:.6g}"

    def recon_th(mt):
        if mt not in data["mf3"]:
            return ""
        try:
            return f"{xs_at(data, mt, THERMAL_EV):.6g}"
        except (NotImplementedError, ValueError):
            return ""

    # --- MF=1 neutron multiplicity (fissile nuclides only)
    nu = data["nu"]
    nu_rows, group_rows = [], []
    for name, mt in (("total", 452), ("delayed", 455), ("prompt", 456)):
        e = nu.get(name)
        if not e or "error" in e:
            continue
        y = e["yield"] if "yield" in e else e
        if y["LNU"] == 2:
            x, v, seg = y["table"]
            for j, (en, val) in enumerate(zip(x, v)):
                nu_rows.append({"nuclide": nuc, "ZA": ZA, "quantity": name, "MT": mt, "LNU": 2,
                                "energy_eV": f"{en:.9g}", "nubar": f"{val:.9g}",
                                "interp_to_next": seg[j] if j < len(seg) else "", "poly_coeffs": ""})
        else:
            nu_rows.append({"nuclide": nuc, "ZA": ZA, "quantity": name, "MT": mt, "LNU": 1,
                            "energy_eV": "", "nubar": "", "interp_to_next": "",
                            "poly_coeffs": ";".join(f"{c:.9g}" for c in y["coeffs"])})
    d = nu.get("delayed")
    if d and "error" not in d:
        for en, pairs in d["groups"]:
            for j, (lam, alpha) in enumerate(pairs, 1):
                group_rows.append({"nuclide": nuc, "ZA": ZA, "LDG": d["LDG"], "group": j,
                                   "energy_eV": "" if en is None else f"{en:.9g}",
                                   "decay_const_per_s": f"{lam:.9g}",
                                   "half_life_s": f"{math.log(2) / lam:.9g}" if lam > 0 else "",
                                   "abundance": "" if alpha is None else f"{alpha:.9g}"})
    nt, npr, nd = (nu_at(nu.get(k), THERMAL_EV) for k in ("total", "prompt", "delayed"))
    if nt is None and npr is not None and nd is not None:
        nt = npr + nd
    note = ""
    errs = [f"{k}: {v['error']}" for k, v in nu.items() if "error" in v]
    if errs:
        note = "; ".join(errs)
    elif None not in (nt, npr, nd) and abs(nt - npr - nd) > 1e-3:
        note = f"total differs from prompt+delayed by {nt - npr - nd:.4g}"
    fmt = lambda v: "" if v is None else f"{v:.6g}"
    nu_summary = {"LDG": d["LDG"] if d and "error" not in d else "",
                  "n_delayed_groups": len(d["groups"][0][1]) if d and "error" not in d and d["groups"] else "",
                  "nu_total_0.0253eV": fmt(nt), "nu_prompt_0.0253eV": fmt(npr), "nu_delayed_0.0253eV": fmt(nd),
                  "beta_delayed_fraction_0.0253eV": fmt(nd / nt) if nd is not None and nt else "",
                  "nu_note": note}

    first = mf2["ranges"][0] if mf2 and mf2["ranges"] else None
    complete = LRP != 1
    if mf2 is None:
        recon_note = data["mf2_error"] or "no MF2"
    else:
        cover = next((r for r in mf2["ranges"] if r["EL"] <= THERMAL_EV <= r["EH"]), None)
        if cover is None or cover["LRU"] == 0 or (cover["LRU"] == 1 and cover["LRF"] in (1, 2)):
            recon_note = "reconstructed (SLBW/MLBW)" if cover and cover["LRU"] == 1 else "no resonance at 0.0253 eV"
        else:
            recon_note = f"not reconstructed: {cover['status'] if cover['status'] != 'ok' else FORMALISM.get(cover['LRF'])}"
    row = {"nuclide": nuc, "ZA": ZA, "Z": data["Z"], "A": data["A"], "isomer": LISO,
           "file": data["file"], "LRP": "" if LRP is None else int(LRP), "mf3_complete": int(complete),
           "has_MF2": int(mf2 is not None),
           "n_res_ranges": len(mf2["ranges"]) if mf2 else "",
           "first_range_EL_eV": first["EL"] if first else "", "first_range_EH_eV": first["EH"] if first else "",
           "first_range_LRU": first["LRU"] if first else "", "first_range_LRF": first["LRF"] if first else "",
           "first_range_formalism": FORMALISM.get(first["LRF"], "?") if first and first["LRU"] == 1 else "",
           "n_resonances_parsed": n_res,
           "n_mf3_reactions": len(data["mf3_mts"]), "mf3_mts": ";".join(map(str, data["mf3_mts"])),
           "mf3_total_0.0253eV_b": mf3_th(1), "mf3_elastic_0.0253eV_b": mf3_th(2),
           "mf3_fission_0.0253eV_b": mf3_th(18), "mf3_capture_0.0253eV_b": mf3_th(102),
           "recon_fission_0.0253eV_b": recon_th(18), "recon_capture_0.0253eV_b": recon_th(102),
           "recon_note": recon_note}
    row.update(nu_summary)
    return row, xs_rows, res_rows, range_rows, nu_rows, group_rows


def neutron_to_csv(folder, outdir=None, mts=DEFAULT_MTS, emax_eV=None):
    """
    Parse every neutron file in `folder` (recursively) and write six CSV files:
      neutron_xs_mf3.csv, neutron_summary.csv, neutron_resonances.csv, neutron_res_ranges.csv,
      neutron_nubar.csv, neutron_delayed_groups.csv
    mts      : MT numbers to write pointwise (default total/elastic/fission/capture) or "all".
    emax_eV  : optionally drop MF=3 points above this energy.
    """
    outdir = outdir or os.path.join(folder, "csv_out")
    os.makedirs(outdir, exist_ok=True)
    files = find_files(folder)
    if not files:
        raise FileNotFoundError(f"No files found in {folder}")
    xs_cols = ["nuclide", "ZA", "isomer", "MT", "reaction", "energy_eV", "xs_barns", "interp_to_next"]
    sum_cols = ["nuclide", "ZA", "Z", "A", "isomer", "file", "LRP", "mf3_complete", "has_MF2",
                "n_res_ranges", "first_range_EL_eV", "first_range_EH_eV", "first_range_LRU",
                "first_range_LRF", "first_range_formalism", "n_resonances_parsed", "n_mf3_reactions",
                "mf3_mts", "mf3_total_0.0253eV_b", "mf3_elastic_0.0253eV_b", "mf3_fission_0.0253eV_b",
                "mf3_capture_0.0253eV_b", "recon_fission_0.0253eV_b", "recon_capture_0.0253eV_b",
                "recon_note", "LDG", "n_delayed_groups", "nu_total_0.0253eV", "nu_prompt_0.0253eV",
                "nu_delayed_0.0253eV", "beta_delayed_fraction_0.0253eV", "nu_note"]
    res_cols = ["nuclide", "range", "formalism", "L", "AWRI", "SPI", "AP", "NAPS", "Er_eV", "J",
                "GT_eV", "GN_eV", "GG_eV", "GF_eV(GFA for RM)", "GFB_eV(RM only)"]
    rng_cols = ["nuclide", "range", "EL_eV", "EH_eV", "LRU", "LRF", "formalism", "NRO", "NAPS", "SPI",
                "AP", "n_L", "n_resonances", "status"]
    nu_cols = ["nuclide", "ZA", "quantity", "MT", "LNU", "energy_eV", "nubar", "interp_to_next", "poly_coeffs"]
    grp_cols = ["nuclide", "ZA", "LDG", "group", "energy_eV", "decay_const_per_s", "half_life_s", "abundance"]
    paths = {n: os.path.join(outdir, n) for n in
             ("neutron_xs_mf3.csv", "neutron_summary.csv", "neutron_resonances.csv", "neutron_res_ranges.csv",
              "neutron_nubar.csv", "neutron_delayed_groups.csv")}
    n_ok = n_skip = n_pts = n_res = 0
    errors, skipped = [], []
    with open(paths["neutron_xs_mf3.csv"], "w", newline="", encoding="utf-8") as f1, \
            open(paths["neutron_summary.csv"], "w", newline="", encoding="utf-8") as f2, \
            open(paths["neutron_resonances.csv"], "w", newline="", encoding="utf-8") as f3, \
            open(paths["neutron_res_ranges.csv"], "w", newline="", encoding="utf-8") as f4, \
            open(paths["neutron_nubar.csv"], "w", newline="", encoding="utf-8") as f5, \
            open(paths["neutron_delayed_groups.csv"], "w", newline="", encoding="utf-8") as f6:
        w1, w2 = csv.DictWriter(f1, xs_cols), csv.DictWriter(f2, sum_cols)
        w3, w4 = csv.DictWriter(f3, res_cols), csv.DictWriter(f4, rng_cols)
        w5, w6 = csv.DictWriter(f5, nu_cols), csv.DictWriter(f6, grp_cols)
        for w in (w1, w2, w3, w4, w5, w6):
            w.writeheader()
        for k, path in enumerate(files, 1):
            try:
                res = parse_neutron_file(path, mts, emax_eV)
            except Exception as e:
                errors.append((os.path.basename(path), repr(e)))
                continue
            if res is None:
                n_skip += 1
                skipped.append(path)
                continue
            row, xs, rrows, grows, nrows, grprows = res
            w2.writerow(row)
            w1.writerows(xs)
            w3.writerows(rrows)
            w4.writerows(grows)
            w5.writerows(nrows)
            w6.writerows(grprows)
            n_ok += 1
            n_pts += len(xs)
            n_res += len(rrows)
            if k % 50 == 0:
                print(f"  neutron: {k}/{len(files)} files")
    print(f"Neutron: {n_ok} nuclides, {n_pts} MF3 points, {n_res} resonances "
          f"({n_skip} files without MF3, {len(errors)} errors) -> {outdir}")
    for name, err in errors[:5]:
        print("   error:", name, err)
    for path in skipped:
        print("   skipped (no MF=3 section):", path)
    return paths


# ----------------------------------------------------------------------------

if __name__ == "__main__":
    # ---- Edit these, then Run Python File ----
    BASE = r"C:\Users\poule\Downloads\ENDF-B-VIII.1"
    FOLDER = r"C:\Users\poule\OneDrive\Documents\Baccalauréat Mathématiques\A2026\Modélisation mathématique MAT-2420\Devoir2"
    DECAY_DIR = os.path.join(BASE, "decay-version.VIII.1")
    NEUTRON_DIR = os.path.join(BASE, "neutrons-version.VIII.1")
    OUT_DIR = os.path.join(FOLDER, "csv_out")

    decay_to_csv(DECAY_DIR, OUT_DIR)
    neutron_to_csv(NEUTRON_DIR, OUT_DIR, mts=(1, 2, 18, 102))   # or mts="all"

    # Single-file example: thermal capture of Xe-135 = MF3 background + resonance part
    #   d = load_endf(os.path.join(NEUTRON_DIR, "n-054_Xe_135.endf"))
    #   print(xs_at(d, 102, 0.0253))
