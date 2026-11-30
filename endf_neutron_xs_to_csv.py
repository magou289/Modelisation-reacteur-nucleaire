"""
ENDF/B neutron cross sections -> ONE CSV, with the resonance region fully reconstructed.

WHY THIS IS NEEDED
In a neutron file the pointwise table (MF=3) is only a *background* wherever the evaluation
gives resonance parameters (MF=2).  E.g. Xe-135 capture is 0 b in MF=3 from 1e-5 eV to 100 keV;
the real curve (2.65e6 b at 0.0253 eV) comes entirely from the MF=2 parameters.
This script adds the two together:   sigma(E) = MF3 background(E) + resonance part(E).

In VS Code: edit the paths at the bottom and press Run, or

    from endf_neutron_xs_to_csv import neutron_xs_to_csv
    neutron_xs_to_csv(r"...\\neutrons-version.VIII.1", r"...\\neutron_xs_all.csv")
    neutron_xs_to_csv(r"...\\n-054_Xe_135.endf", "xe135.csv")              # one file
    neutron_xs_to_csv(folder, out, nuclides=["U-235", "Xe-135", "I-135"])   # a selection
    neutron_xs_to_csv(folder, "all.csv.gz", mts="all")                      # everything, gzipped

OUTPUT (single file, long format)
    nuclide, ZA, isomer, MT, reaction, energy_eV, xs_barns, treatment
    MT 1 total, 2 elastic, 18 fission, 102 capture are reconstructed (background + resonances);
    with mts="all" every other MF=3 reaction is written as tabulated.
    Between consecutive rows interpolate LINEARLY (grid refined until linear interpolation of the
    resonance part reproduces the formulas to `rtol`).  Discontinuities are written as two rows
    one machine-epsilon apart.

WHAT IS RECONSTRUCTED (0 K, i.e. exactly what the evaluation specifies; no Doppler broadening)
    resolved:    LRF=1 SLBW, LRF=2 MLBW, LRF=3 Reich-Moore
    unresolved:  LRU=2, LRF=1 and LRF=2, infinite dilution (no self-shielding), width fluctuations
    NOT IMPLEMENTED: LRF=4 Adler-Adler, LRF=7 R-matrix limited.  These nuclides are still written,
    but their `treatment` says "INCOMPLETE" and the resonance part is missing.
    LRP=0/2 or no MF=2: MF=3 is already complete and is used as is.

"Measured data": these are the EVALUATED data (fits to measurements) that the ENDF/B library
specifies; there is no separate "raw measurement" in the files.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # we parallelise over nuclides instead

import csv
import gzip
import itertools
import math
import multiprocessing
import time
from concurrent import futures

import numpy as np

ELEMENTS = (
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg "
    "Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
).split()

KCONST = 2.196771e-3        # k = KCONST * A/(A+1) * sqrt(E[eV])   in (1e-12 cm)^-1  -> pi/k^2 in barns
REACTIONS = {1: "total", 2: "elastic", 3: "nonelastic", 4: "inelastic", 16: "(n,2n)", 17: "(n,3n)",
             18: "fission", 19: "fission_1st", 20: "fission_2nd", 21: "fission_3rd", 22: "(n,n+a)",
             28: "(n,n+p)", 91: "inelastic_cont", 102: "(n,gamma)", 103: "(n,p)", 104: "(n,d)",
             105: "(n,t)", 106: "(n,3He)", 107: "(n,alpha)"}
RES_MTS = (1, 2, 18, 102)   # reactions that receive a resonance contribution


def reaction_name(mt):
    return f"inelastic_level_{mt - 50}" if 51 <= mt <= 90 else REACTIONS.get(mt, f"MT{mt}")


# ============================================================================
# ENDF record helpers
# ============================================================================

def efloat(s):
    s = s.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        i = max(s.rfind("+"), s.rfind("-"))
        return float(s[:i] + "e" + s[i:])


def fields(line):
    return [efloat(line[k * 11:(k + 1) * 11]) for k in range(6)]


def cont(line):
    """-> (C1, C2, L1, L2, N1, N2)"""
    v = fields(line)
    return v[0], v[1], int(round(v[2])), int(round(v[3])), int(round(v[4])), int(round(v[5]))


def read_lines(path):
    with open(path, encoding="latin-1") as f:
        return [ln.rstrip("\r\n").ljust(80) for ln in f]


def index_sections(lines):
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


def read_list(sec, p, n):
    rows = (n + 5) // 6
    vals = [v for ln in sec[p:p + rows] for v in fields(ln)][:n]
    return np.array(vals, float), rows


def parse_tab1(sec, p):
    c = cont(sec[p])
    nr, npts = c[4], c[5]
    ni, nd = (nr + 2) // 3, (npts + 2) // 3
    iv = [v for ln in sec[p + 1:p + 1 + ni] for v in fields(ln)][:2 * nr]
    nbt = [int(round(v)) for v in iv[0::2]]
    lw = [int(round(v)) for v in iv[1::2]]
    dv = [v for ln in sec[p + 1 + ni:p + 1 + ni + nd] for v in fields(ln)][:2 * npts]
    x, y = np.array(dv[0::2], float), np.array(dv[1::2], float)
    for i in range(1, len(x)):                      # vertical jumps -> one ulp apart
        if x[i] <= x[i - 1]:
            x[i] = np.nextafter(x[i - 1], np.inf)
    law = np.empty(max(npts - 1, 0), int)
    for j in range(npts - 1):
        r = next((q for q, nb in enumerate(nbt) if nb >= j + 2), len(nbt) - 1)
        law[j] = lw[r]
    return {"x": x, "y": y, "law": law, "nlines": 1 + ni + nd}


def interp(E, x, y, law):
    """Vectorised ENDF interpolation (laws 1-5); 0 outside the table."""
    E = np.asarray(E, float)
    if x.size < 2:
        return np.zeros_like(E)
    j = np.clip(np.searchsorted(x, E, side="right") - 1, 0, x.size - 2)
    x0, x1, y0, y1 = x[j], x[j + 1], y[j], y[j + 1]
    lw = law[j]
    with np.errstate(all="ignore"):
        dx = x1 - x0
        tl = np.where(dx > 0, (E - x0) / dx, 0.0)
        lin = y0 + (y1 - y0) * tl
        okx = (x0 > 0) & (x1 > x0) & (E > 0)
        tg = np.where(okx, np.log(np.where(okx, E, 1) / np.where(okx, x0, 1)) /
                      np.log(np.where(okx, x1, 2) / np.where(okx, x0, 1)), tl)
        oky = (y0 > 0) & (y1 > 0)
        l0, l1 = np.log(np.where(oky, y0, 1.0)), np.log(np.where(oky, y1, 1.0))
        v3 = y0 + (y1 - y0) * tg
        v4 = np.where(oky, np.exp(l0 + (l1 - l0) * tl), lin)
        v5 = np.where(oky, np.exp(l0 + (l1 - l0) * tg), lin)
        out = np.where(lw == 1, y0, np.where(lw == 3, v3, np.where(lw == 4, v4, np.where(lw == 5, v5, lin))))
    return np.where((E >= x[0]) & (E <= x[-1]), out, 0.0)


def nuclide_label(Z, A, state):
    suf = {0: "", 1: "m", 2: "n"}.get(state, f"m{state}")
    return f"{ELEMENTS[Z] if 0 <= Z < len(ELEMENTS) else 'Z' + str(Z)}-{A}{suf}"


def peek_label(path):
    """Nuclide label from the first lines of the file (cheap); None if it is not an ENDF neutron file."""
    try:
        with open(path, encoding="latin-1") as f:
            head = [next(f).rstrip("\r\n").ljust(80) for _ in range(3)]
        za = int(round(efloat(head[1][0:11])))
        liso = int(round(efloat(head[2][33:44])))
        if not (1000 <= za < 120000) or head[1][70:75].strip() != "1451":
            return None
        return nuclide_label(za // 1000, za % 1000, liso)
    except (StopIteration, ValueError, IndexError, OSError):
        return None


def find_files(path):
    """A file, or every file under a folder (any extension; non-ENDF files are skipped later)."""
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        parent = os.path.dirname(path.rstrip("\\/"))
        hint = ""
        if os.path.isdir(parent):
            hint = "\n  The parent folder exists and contains: " + ", ".join(sorted(os.listdir(parent))[:25])
        raise FileNotFoundError(f"Folder does not exist: {path}{hint}")
    out = [os.path.join(r, fn) for r, _, files in os.walk(path) for fn in files if not fn.startswith(".")]
    if not out:
        sub = ", ".join(sorted(os.listdir(path))[:25]) or "(empty)"
        raise FileNotFoundError(f"The folder exists but contains no files: {path}\n  It contains: {sub}")
    return sorted(out)


def locate_folder(prefix, roots, max_depth=4):
    """First folder whose name starts with `prefix` found under any of `roots` (breadth-limited)."""
    for root in roots:
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip("\\/").count(os.sep)
        for r, dirs, _ in os.walk(root):
            if r.count(os.sep) - base_depth >= max_depth:
                dirs[:] = []
            for d in sorted(dirs):
                cand = os.path.join(r, d)
                if d.lower().startswith(prefix.lower()) and any(files for _, _, files in os.walk(cand)):
                    return cand                      # only folders that actually contain files
    return None


# ============================================================================
# Penetrability, shift factor, hard-sphere phase  (ENDF-6 manual, section D.1.1)
# ============================================================================

def pen(l, rho, rh):
    r2 = rho * rho
    h2 = rh * rh
    if l == 0:
        return rho, np.zeros_like(rho), rh
    if l == 1:
        d = 1 + r2
        return rho * r2 / d, -1 / d, rh - np.arctan(rh)
    if l == 2:
        d = 9 + 3 * r2 + r2 ** 2
        return rho * r2 ** 2 / d, -(18 + 3 * r2) / d, rh - np.arctan2(3 * rh, 3 - h2)
    if l == 3:
        d = 225 + 45 * r2 + 6 * r2 ** 2 + r2 ** 3
        return rho ** 7 / d, -(675 + 90 * r2 + 6 * r2 ** 2) / d, rh - np.arctan2(rh * (15 - h2), 15 - 6 * h2)
    if l == 4:
        d = 11025 + 1575 * r2 + 135 * r2 ** 2 + 10 * r2 ** 3 + r2 ** 4
        return (rho ** 9 / d, -(44100 + 4725 * r2 + 270 * r2 ** 2 + 10 * r2 ** 3) / d,
                rh - np.arctan2(rh * (105 - 10 * h2), 105 - 45 * h2 + h2 ** 2))
    raise ValueError(f"l={l} > 4 not supported")


def ap_at(rng, E):
    if rng.get("AP_tab") is not None:
        t = rng["AP_tab"]
        return interp(np.clip(E, t["x"][0], t["x"][-1]), t["x"], t["y"], t["law"])
    return np.full_like(np.asarray(E, float), rng["AP"])


def channel(rng, AWRI, l, E, apl=0.0):
    """k, P, S, phi at energies E."""
    E = np.asarray(E, float)
    k = KCONST * AWRI / (AWRI + 1) * np.sqrt(np.abs(E))
    ap = ap_at(rng, E)
    a = (0.123 * AWRI ** (1 / 3) + 0.08) if rng["NAPS"] == 0 else ap
    aphat = apl if apl else ap
    return (k,) + pen(l, k * a, k * aphat)


def _chunks(n, m, budget=150_000):
    step = max(1, budget // max(m, 1))
    for a in range(0, n, step):
        yield slice(a, min(n, a + step))


# ============================================================================
# MF=2 parsing
# ============================================================================

def parse_mf2(sec):
    """-> dict(ranges=[...], isotope header).  Unsupported ranges get a 'status' note."""
    out = {"ranges": []}
    p = 1
    c = cont(sec[p])
    LFW, NER = c[3], c[4]
    p += 1
    for ir in range(NER):
        EL, EH, LRU, LRF, NRO, NAPS = cont(sec[p])
        r0 = p
        p += 1
        rng = {"EL": EL, "EH": EH, "LRU": LRU, "LRF": LRF, "NRO": NRO, "NAPS": NAPS, "blocks": [],
               "AP_tab": None, "status": "ok", "LFW": LFW, "SPI": 0.0, "AP": 0.0, "LSSF": 0}
        if NRO:
            rng["AP_tab"] = parse_tab1(sec, p)
            p += rng["AP_tab"]["nlines"]
        try:
            if LRU == 0:
                c = cont(sec[p])
                rng["SPI"], rng["AP"] = c[0], c[1]
                p += 1
                rng["status"] = "scattering radius only"
            elif LRU == 1 and LRF in (1, 2, 3):
                c = cont(sec[p])
                rng["SPI"], rng["AP"], nls = c[0], c[1], c[4]
                p += 1
                for _ in range(nls):
                    c = cont(sec[p])
                    p += 1
                    nrs = c[5]
                    arr, rows = read_list(sec, p, 6 * nrs)
                    p += rows
                    rng["blocks"].append({"l": c[2], "AWRI": c[0], "QX": c[1] if LRF != 3 else 0.0,
                                          "APL": c[1] if LRF == 3 else 0.0, "LRX": c[3] if LRF != 3 else 0,
                                          "res": arr.reshape(nrs, 6)})
            elif LRU == 2 and LRF == 2:
                c = cont(sec[p])
                rng["SPI"], rng["AP"], rng["LSSF"], nls = c[0], c[1], c[2], c[4]
                p += 1
                for _ in range(nls):
                    c = cont(sec[p])
                    p += 1
                    blk = {"l": c[2], "AWRI": c[0], "Js": []}
                    for _ in range(c[4]):
                        cj = cont(sec[p])
                        p += 1
                        ne = cj[5]
                        v, rows = read_list(sec, p, 6 * ne + 6)
                        p += rows
                        t = v[6:].reshape(ne, 6)
                        blk["Js"].append({"AJ": cj[0], "INT": cj[2], "AMUX": v[2], "AMUN": v[3], "AMUG": v[4],
                                          "AMUF": v[5], "ES": t[:, 0], "D": t[:, 1], "GX": t[:, 2],
                                          "GN0": t[:, 3], "GG": t[:, 4], "GF": t[:, 5]})
                    rng["blocks"].append(blk)
            elif LRU == 2 and LRF == 1:
                c = cont(sec[p])
                rng["SPI"], rng["AP"], rng["LSSF"] = c[0], c[1], c[2]
                p += 1
                if LFW == 1:
                    ne, nls = c[4], c[5]
                    ES, rows = read_list(sec, p, ne)
                    p += rows
                else:
                    nls, ES = c[4], np.array([EL, EH])
                for _ in range(nls):
                    c = cont(sec[p])
                    p += 1
                    blk = {"l": c[2], "AWRI": c[0], "Js": []}
                    if LFW == 0:
                        nj = c[5]
                        arr, rows = read_list(sec, p, 6 * nj)
                        p += rows
                        for D, AJ, AMUN, GN0, GG, _gf in arr.reshape(nj, 6):
                            one = lambda v: np.array([v, v], float)
                            blk["Js"].append({"AJ": AJ, "INT": 2, "AMUX": 0.0, "AMUN": AMUN, "AMUG": 0.0,
                                              "AMUF": 0.0, "ES": ES, "D": one(D), "GX": one(0.0),
                                              "GN0": one(GN0), "GG": one(GG), "GF": one(0.0)})
                    else:
                        for _ in range(c[4]):
                            cj = cont(sec[p])
                            p += 1
                            ne = len(ES)
                            v, rows = read_list(sec, p, ne + 6)
                            p += rows
                            full = lambda x: np.full(ne, x)
                            blk["Js"].append({"AJ": v[1], "INT": 2, "AMUX": 0.0, "AMUN": v[2], "AMUG": 0.0,
                                              "AMUF": float(cj[3]), "ES": ES, "D": full(v[0]), "GX": full(0.0),
                                              "GN0": full(v[3]), "GG": full(v[4]), "GF": v[6:]})
                    rng["blocks"].append(blk)
            else:
                rng["status"] = f"unsupported LRU={LRU} LRF={LRF}"
        except (IndexError, ValueError) as e:
            rng["status"] = f"parse error ({e})"
        if rng["status"].startswith(("unsupported", "parse error")) and ir < NER - 1:
            # find the next range header: its lower energy equals this EH
            q = next((q for q in range(p, len(sec)) if abs(fields(sec[q])[0] - EH) <= 1e-9 * EH
                      and cont(sec[q])[2] in (1, 2) and cont(sec[q])[3] in (1, 2, 3, 4, 7)
                      and fields(sec[q])[1] > EH), None)
            if q is None:
                out["ranges"].append(rng)
                break
            p = q
        out["ranges"].append(rng)
    return out


# ============================================================================
# Resolved-range reconstruction
# ============================================================================

def _g(J, spi):
    return (2 * J + 1) / (2 * (2 * spi + 1))


def rrr_blw(rng, E, multilevel):
    """SLBW / MLBW.  Returns (elastic incl. potential, capture, fission, competitive)."""
    n = len(E)
    el, cap, fis, comp = (np.zeros(n) for _ in range(4))
    spi = rng["SPI"]
    for blk in rng["blocks"]:
        l, AWRI, res = blk["l"], blk["AWRI"], blk["res"]
        k, P, S, phi = channel(rng, AWRI, l, E)
        pik2 = np.pi / k ** 2
        s2, sin2phi2 = np.sin(phi) ** 2, np.sin(2 * phi)
        el += 4 * pik2 * (2 * l + 1) * s2
        if len(res) == 0:
            continue
        for J in np.unique(res[:, 1]):
            r = res[res[:, 1] == J]
            Er, GT, GN, GG, GF = r[:, 0], r[:, 2], r[:, 3], r[:, 4], r[:, 5]
            GX = np.maximum(GT - GN - GG - GF, 0.0) if blk["LRX"] else np.zeros_like(GN)
            kr = KCONST * AWRI / (AWRI + 1) * np.sqrt(np.abs(Er))
            apr = ap_at(rng, np.abs(Er))
            ar = (0.123 * AWRI ** (1 / 3) + 0.08) if rng["NAPS"] == 0 else apr
            Pr, Sr, _ = pen(l, kr * ar, kr * apr)
            gJ = _g(J, spi)
            hasf, hasx = bool(np.any(GF)), bool(np.any(GX))
            for sl in _chunks(n, len(r)):
                Ec = E[sl][:, None]
                Gn = GN[None, :] * (P[sl][:, None] / Pr[None, :])
                dl = Ec - (Er[None, :] + (Sr[None, :] - S[sl][:, None]) / (2 * Pr[None, :]) * GN[None, :])
                Gam = Gn + (GG + GF + GX)[None, :]
                inv = 1.0 / (dl * dl + 0.25 * Gam * Gam)
                Gi = Gn * inv
                pk = pik2[sl] * gJ
                cap[sl] += pk * (Gi @ GG)
                if hasf:
                    fis[sl] += pk * (Gi @ GF)
                if hasx:
                    comp[sl] += pk * (Gi @ GX)
                if multilevel:
                    sre = 0.5 * np.sum(Gi * Gam, axis=1)           # Re  sum i Gn/(dl + i Gam/2)
                    sim = np.sum(Gi * dl, axis=1)                  # Im
                    U = np.exp(-2j * phi[sl]) * (1 - sre - 1j * sim)
                    el[sl] += pk * (np.abs(1 - U) ** 2 - 4 * s2[sl])
                else:
                    el[sl] += pk * (np.sum(Gi * Gn, axis=1) - 2 * s2[sl] * np.sum(Gi * Gam, axis=1)
                                    + 2 * sin2phi2[sl] * np.sum(Gi * dl, axis=1))
    return el, cap, fis, comp


def rrr_rm(rng, E):
    """Reich-Moore: neutron channel + up to two fission channels, capture eliminated."""
    n = len(E)
    el, cap, fis, comp = (np.zeros(n) for _ in range(4))
    spi = rng["SPI"]
    for blk in rng["blocks"]:
        l, AWRI, res = blk["l"], blk["AWRI"], blk["res"]
        k, P, S, phi = channel(rng, AWRI, l, E, blk["APL"])
        pik2 = np.pi / k ** 2
        s2 = np.sin(phi) ** 2
        el += 4 * pik2 * (2 * l + 1) * s2
        if len(res) == 0:
            continue
        for J in np.unique(res[:, 1]):
            r = res[res[:, 1] == J]
            Er, GN, GG, GFA, GFB = r[:, 0], r[:, 2], r[:, 3], r[:, 4], r[:, 5]
            kr = KCONST * AWRI / (AWRI + 1) * np.sqrt(np.abs(Er))
            apr = ap_at(rng, np.abs(Er))
            ar = (0.123 * AWRI ** (1 / 3) + 0.08) if rng["NAPS"] == 0 else apr
            Pr, _, _ = pen(l, kr * ar, kr * (blk["APL"] or apr))
            cols = [np.sign(GN) * np.sqrt(np.abs(GN) / (2 * Pr))]
            for G in (GFA, GFB):
                if np.any(G != 0):
                    cols.append(np.sign(G) * np.sqrt(np.abs(G) / 2))
            amp = np.stack(cols, axis=1)                       # (M, C)
            C = amp.shape[1]
            AA = (amp[:, :, None] * amp[:, None, :]).reshape(len(amp), C * C).astype(complex)
            gJ = _g(J, spi)
            eye = np.eye(C)[None]
            for sl in _chunks(n, len(r)):
                inv = 1.0 / (Er[None, :] - E[sl][:, None] - 0.5j * GG[None, :])      # (n, M)
                R = (inv @ AA).reshape(-1, C, C)
                Ld = np.ones((len(inv), C), complex) * 1j
                Ld[:, 0] = 1j * P[sl]
                X = np.linalg.solve(eye - R * Ld[:, None, :], R)
                Unn = np.exp(-2j * phi[sl]) * (1 + 2j * P[sl] * X[:, 0, 0])
                f = np.sum(np.abs(2j * np.sqrt(P[sl])[:, None] * X[:, 0, 1:]) ** 2, axis=1) if C > 1 else 0.0
                pk = pik2[sl] * gJ
                el[sl] += pk * (np.abs(1 - Unn) ** 2 - 4 * s2[sl])
                fis[sl] += pk * f
                cap[sl] += pk * (1 - np.abs(Unn) ** 2 - f)
    return el, cap, fis, comp


# ============================================================================
# Unresolved-range averages (infinite dilution, chi-square width fluctuations)
# ============================================================================
_GLX, _GLW = np.polynomial.legendre.leggauss(96)
_GLT, _GLW = 0.5 * (_GLX + 1), 0.5 * _GLW


def _F(m, nu, s):
    return np.exp(-s * m) if nu <= 0 else (1 + 2 * s * m / nu) ** (-nu / 2)


def _G(m, nu, s):
    return m * np.exp(-s * m) if nu <= 0 else m * (1 + 2 * s * m / nu) ** (-nu / 2 - 1)


def _H(m, nu, s):
    return m * m * np.exp(-s * m) if nu <= 0 else m * m * (1 + 2 / nu) * (1 + 2 * s * m / nu) ** (-nu / 2 - 2)


def fluctuation(Gn, Gg, Gf, Gx, dn, dg, df, dx):
    """<GnGg/G>, <GnGf/G>, <GnGx/G>, <Gn^2/G> for mean widths (arrays over energy)."""
    ref = (Gn + Gg + Gf + Gx)[:, None]
    t = _GLT[None, :]
    s = t / (1 - t) / ref
    w = _GLW[None, :] / (1 - t) ** 2 / ref
    one = np.ones_like(s)
    Fg, Ff, Fx = _F(Gg[:, None], dg, s), (_F(Gf[:, None], df, s) if np.any(Gf > 0) else one), \
        (_F(Gx[:, None], dx, s) if np.any(Gx > 0) else one)
    Gnn = _G(Gn[:, None], dn, s)
    Hn = _H(Gn[:, None], dn, s)
    Ing = np.sum(w * Gnn * _G(Gg[:, None], dg, s) * Ff * Fx, axis=1)
    Inf = np.sum(w * Gnn * (_G(Gf[:, None], df, s) if np.any(Gf > 0) else 0 * s) * Fg * Fx, axis=1)
    Inx = np.sum(w * Gnn * (_G(Gx[:, None], dx, s) if np.any(Gx > 0) else 0 * s) * Fg * Ff, axis=1)
    Inn = np.sum(w * Hn * Fg * Ff * Fx, axis=1)
    return Ing, Inf, Inx, Inn


def urr(rng, E):
    n = len(E)
    el, cap, fis, comp = (np.zeros(n) for _ in range(4))
    spi = rng["SPI"]
    for blk in rng["blocks"]:
        l, AWRI = blk["l"], blk["AWRI"]
        k, P, S, phi = channel(rng, AWRI, l, E)
        rho = k * ((0.123 * AWRI ** (1 / 3) + 0.08) if rng["NAPS"] == 0 else ap_at(rng, E))
        vl = pen(l, rho, rho)[0] / rho
        pik2, s2 = np.pi / k ** 2, np.sin(phi) ** 2
        el += 4 * pik2 * (2 * l + 1) * s2
        for J in blk["Js"]:
            law = np.full(len(J["ES"]) - 1, J["INT"], int)
            Ec = np.clip(E, J["ES"][0], J["ES"][-1])
            f = lambda a: interp(Ec, J["ES"], a, law)
            D, Gg, Gf, Gx = f(J["D"]), f(J["GG"]), np.maximum(f(J["GF"]), 0), np.maximum(f(J["GX"]), 0)
            Gn = f(J["GN0"]) * np.sqrt(E) * vl
            Ing, Inf, Inx, Inn = fluctuation(Gn, Gg, Gf, Gx, J["AMUN"], J["AMUG"], J["AMUF"], J["AMUX"])
            gJ = _g(J["AJ"], spi)
            pk = 2 * np.pi * pik2 * gJ / D
            cap += pk * Ing
            fis += pk * Inf
            comp += pk * Inx
            el += pk * Inn - 2 * pk * s2 * Gn        # (2pi^2/k^2) g <Gn^2/G>/D - (4pi^2/k^2) g sin^2(phi) <Gn>/D
    return el, cap, fis, comp


# ============================================================================
# One range -> adaptive pointwise grid
# ============================================================================

def eval_range(rng, E):
    if rng["LRU"] == 1 and rng["LRF"] == 3:
        v = rrr_rm(rng, E)
    elif rng["LRU"] == 1:
        v = rrr_blw(rng, E, multilevel=(rng["LRF"] == 2))
    else:
        v = urr(rng, E)
    return np.stack(v, axis=1)


def build_grid(rng, extra, rtol, atol, max_pts):
    EL, EH = rng["EL"], rng["EH"]
    pts = [np.array([EL, EH]), np.logspace(np.log10(EL), np.log10(EH), max(8, int(10 * np.log10(EH / EL))))]
    for blk in rng["blocks"]:
        if "res" in blk and len(blk["res"]):
            Er = np.abs(blk["res"][:, 0])
            w = np.abs(blk["res"][:, 2]) + np.abs(blk["res"][:, 3]) + np.abs(blk["res"][:, 4]) + np.abs(blk["res"][:, 5])
            for f in (-30, -5, -1, 0, 1, 5, 30):
                pts.append(Er + f * np.maximum(w, 1e-12 * Er))
        if "Js" in blk:
            for J in blk["Js"]:
                pts.append(np.asarray(J["ES"], float))
    pts.append(extra)
    E = np.concatenate(pts)
    E = np.unique(E[(E >= EL) & (E <= EH)])
    if rng["LRU"] == 2:                                   # smooth: log grid is enough
        E = np.unique(np.concatenate([E, np.logspace(np.log10(EL), np.log10(EH), max(10, int(30 * np.log10(EH / EL))))]))
        return E, eval_range(rng, E), True
    V = eval_range(rng, E)
    ok = True
    for _ in range(40):
        Em = 0.5 * (E[:-1] + E[1:])
        Vm = eval_range(rng, Em)
        bad = np.any(np.abs(Vm - 0.5 * (V[:-1] + V[1:])) > rtol * np.abs(Vm) + atol, axis=1)
        bad &= (E[1:] - E[:-1]) > 1e-10 * E[:-1]
        if not bad.any():
            break
        if len(E) + bad.sum() > max_pts:
            ok = False
            break
        E = np.concatenate([E, Em[bad]])
        V = np.concatenate([V, Vm[bad]])
        o = np.argsort(E, kind="stable")
        E, V = E[o], V[o]
    return E, V, ok


# ============================================================================
# One nuclide
# ============================================================================

def process_file(path, mts, rtol, atol, emax, max_pts):
    lines = read_lines(path)
    idx = index_sections(lines)
    mf3 = sorted(mt for (mf, mt) in idx if mf == 3)
    if not mf3 or (1, 451) not in idx:
        return None
    a, b = idx[(1, 451)]
    h = cont(lines[a])
    ZA, LRP, LISO = int(round(h[0])), h[2], cont(lines[a + 1])[3]
    Z, A = ZA // 1000, ZA % 1000
    label = nuclide_label(Z, A, LISO)

    tabs = {}
    for mt in mf3:
        if mts == "all" or mt in mts or mt in RES_MTS:
            s, e = idx[(3, mt)]
            tabs[mt] = parse_tab1(lines[s:e], 1)

    treatment = "MF3 only (no resonance parameters needed)"
    Eres, Vres = np.zeros(0), np.zeros((0, 4))
    if LRP == 1 and (2, 151) in idx:
        s, e = idx[(2, 151)]
        mf2 = parse_mf2(lines[s:e])
        notes, parts_E, parts_V = [], [], []
        prev_EH = None
        extra_all = np.concatenate([tabs[m]["x"] for m in RES_MTS if m in tabs] or [np.zeros(0)])
        for rng in mf2["ranges"]:
            if rng["status"] != "ok" or (rng["LRU"] == 2 and rng["LSSF"] == 1):
                if rng["LRU"] == 2 and rng["LSSF"] == 1:
                    notes.append("URR: MF3 holds the averages (LSSF=1)")
                elif rng["status"] != "scattering radius only":
                    notes.append(f"INCOMPLETE: {rng['EL']:g}-{rng['EH']:g} eV {rng['status']}")
                continue
            if rng["LRU"] not in (1, 2):
                continue
            E, V, ok = build_grid(rng, extra_all, rtol, atol, max_pts)
            if prev_EH is not None and E[0] <= prev_EH:
                E[0] = np.nextafter(prev_EH, np.inf)
            prev_EH = E[-1]
            parts_E.append(E)
            parts_V.append(V)
            form = {(1, 1): "SLBW", (1, 2): "MLBW", (1, 3): "Reich-Moore", (2, 1): "URR(LRF1)",
                    (2, 2): "URR(LRF2)"}[(rng["LRU"], rng["LRF"])]
            notes.append(f"{form} {rng['EL']:g}-{rng['EH']:g} eV" + ("" if ok else " [grid capped]"))
        if parts_E:
            Eres, Vres = np.concatenate(parts_E), np.concatenate(parts_V)
        treatment = "reconstructed 0 K: " + "; ".join(notes) if notes else "MF3 only"
        if any(n.startswith("INCOMPLETE") for n in notes):
            treatment = (treatment if parts_E else "") + (" | " if parts_E else "") + "; ".join(
                n for n in notes if n.startswith("INCOMPLETE"))

    rows = []
    # common grid for the reactions that carry a resonance contribution
    pool = [Eres] + [tabs[m]["x"] for m in RES_MTS if m in tabs]
    Eg = np.unique(np.concatenate(pool)) if sum(len(p) for p in pool) else np.zeros(0)
    if emax is not None:
        Eg = Eg[Eg <= emax]
    comp = np.zeros((len(Eg), 4))
    if len(Eres):
        pos = np.searchsorted(Eg, Eres)
        pos = np.clip(pos, 0, len(Eg) - 1)
        match = Eg[pos] == Eres
        comp[pos[match]] = Vres[match]
        # points of the common grid inside a range that are not in Eres (MF3 energies): evaluate
        # (they are always in Eres because MF3 energies were fed to build_grid)
    res = {1: comp.sum(axis=1), 2: comp[:, 0], 102: comp[:, 1], 18: comp[:, 2]}
    for mt in RES_MTS:
        if mt not in tabs and not np.any(res[mt]):
            continue
        bg = interp(Eg, tabs[mt]["x"], tabs[mt]["y"], tabs[mt]["law"]) if mt in tabs else 0.0
        rows.append((mt, Eg, bg + res[mt]))
    for mt in sorted(tabs):
        if mt in RES_MTS or mts != "all" and mt not in mts:
            continue
        x, y = tabs[mt]["x"], tabs[mt]["y"]
        if emax is not None:
            keep = x <= emax
            x, y = x[keep], y[keep]
        rows.append((mt, x, y))
    return {"label": label, "ZA": ZA, "iso": LISO, "treatment": treatment, "rows": rows}


# ============================================================================
# Public function: everything in ONE csv
# ============================================================================

def _work(task):
    fp, mts, rtol, atol, emax, max_pts = task
    t0 = time.time()
    try:
        return fp, process_file(fp, mts, rtol, atol, emax, max_pts), None, time.time() - t0
    except Exception as e:                                   # report it, keep going
        return fp, None, repr(e), time.time() - t0


def neutron_xs_to_csv(path, outfile, mts=RES_MTS, nuclides=None, rtol=1e-3, atol=1e-6,
                      emax_eV=None, max_points=1_500_000, workers=None):
    """
    path     : neutron sublibrary folder, or a single ENDF file
    outfile  : one CSV (use a .gz extension for gzip); a "<name>_report.csv" is written next to it
    mts      : tuple of MT numbers or "all"; MT 1, 2, 18, 102 are always reconstructed
    nuclides : optional list such as ["U-235", "Xe-135", "I-135"]; None = every nuclide
    rtol/atol: grid refinement tolerance (relative / barns); 5e-3 is ~3x faster and still fine for most uses
    workers  : number of processes (default: CPU cores - 1).  Nuclides are independent, so this scales well.
    """
    files = find_files(path)
    want = None if nuclides is None else {s.strip() for s in nuclides}
    todo = []
    for fp in files:
        lab = peek_label(fp)
        if lab is not None and (want is None or lab in want):
            todo.append(fp)
    if not todo:
        raise FileNotFoundError(f"No ENDF neutron files{'' if want is None else ' for ' + str(sorted(want))} found in {path}")
    todo.sort(key=os.path.getsize, reverse=True)             # biggest first -> better load balance
    tasks = [(fp, mts, rtol, atol, emax_eV, max_points) for fp in todo]
    workers = max(1, workers or (os.cpu_count() or 2) - 1)
    workers = min(workers, len(tasks))

    opener = gzip.open if outfile.lower().endswith(".gz") else open
    os.makedirs(os.path.dirname(os.path.abspath(outfile)), exist_ok=True)
    base = outfile
    for ext in (".gz", ".csv"):
        if base.lower().endswith(ext):
            base = base[:-len(ext)]
    report_path = base + "_report.csv"
    stats = {"nuc": 0, "rows": 0}
    report, t_start = [], time.time()

    with opener(outfile, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["nuclide", "ZA", "isomer", "MT", "reaction", "energy_eV", "xs_barns", "treatment"])

        def handle(res):
            fp, r, err, dt = res
            name = os.path.basename(fp)
            if err or r is None:
                msg = err or "no MF=3 cross-section data (truncated or not a neutron file)"
                report.append((name, name, 0, round(dt, 1), "", msg))
                print(f"  [{len(report)}/{len(tasks)}] ERROR {name}: {msg}", flush=True)
                return
            npts = 0
            for mt, E, S in r["rows"]:
                tr = r["treatment"] if mt in RES_MTS else "MF3 as tabulated"
                w.writerows((r["label"], r["ZA"], r["iso"], mt, reaction_name(mt), f"{e:.9g}", f"{s:.9g}", tr)
                            for e, s in zip(E.tolist(), np.asarray(S).tolist()))
                npts += len(E)
            f.flush()
            stats["nuc"] += 1
            stats["rows"] += npts
            report.append((r["label"], name, npts, round(dt, 1), r["treatment"], ""))
            print(f"  [{len(report)}/{len(tasks)}] {r['label']:<9} {npts:>9,} rows {dt:7.1f} s  {r['treatment'][:60]}",
                  flush=True)

        print(f"Processing {len(tasks)} files with {workers} worker(s)", flush=True)
        if workers == 1:
            for t in tasks:
                handle(_work(t))
        else:
            ctx = multiprocessing.get_context("spawn")       # same behaviour on Windows, macOS, Linux
            with futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                it = iter(tasks)
                pending = {ex.submit(_work, t) for t in itertools.islice(it, workers * 2)}
                while pending:
                    done, pending = futures.wait(pending, return_when=futures.FIRST_COMPLETED)
                    for fut in done:
                        handle(fut.result())
                        nxt = next(it, None)
                        if nxt is not None:
                            pending.add(ex.submit(_work, nxt))

    with open(report_path, "w", newline="", encoding="utf-8") as rf:
        rw = csv.writer(rf)
        rw.writerow(["nuclide", "file", "rows", "seconds", "treatment", "error"])
        rw.writerows(sorted(report))
    incomplete = [r[0] for r in report if "INCOMPLETE" in r[4]]
    errors = [r for r in report if r[5]]
    print(f"Wrote {stats['rows']:,} rows for {stats['nuc']} nuclides in {(time.time() - t_start) / 60:.1f} min -> {outfile}")
    print(f"Report: {report_path}")
    if incomplete:
        print(f"  {len(incomplete)} nuclides with an unsupported resonance formalism: "
              + ", ".join(sorted(incomplete)[:15]) + (" ..." if len(incomplete) > 15 else ""))
    if errors:
        print(f"  {len(errors)} files failed (see report): " + ", ".join(e[1] for e in errors[:8]))
    return outfile


if __name__ == "__main__":      # this guard is REQUIRED on Windows (multiprocessing)
    # ---- Edit these, then Run Python File ----
    BASE = r"C:\Users\poule\OneDrive\Documents\Baccalauréat Mathématiques\A2026\Modélisation mathématique MAT-2420\Devoir2"
    OUT = os.path.join(BASE, "csv_out", "neutron_xs_all.csv.gz")      # .gz = compressed; pandas reads it directly

    # Set this yourself if you know where the library is, e.g. r"C:\Users\poule\Downloads\ENDF-B-VIII.1\neutrons-version.VIII.1"
    NEUTRON_DIR = None
    if NEUTRON_DIR is None:      # otherwise look for a folder called "neutrons-version..." in the usual places
        NEUTRON_DIR = locate_folder("neutrons", [BASE, os.path.join(BASE, "ENDF-B-VIII.1"),
                                                 r"C:\Users\poule\Downloads", r"C:\Users\poule\Documents",
                                                 os.path.dirname(os.path.abspath(__file__))])
    if NEUTRON_DIR is None:
        raise SystemExit("Could not find a folder named 'neutrons-version...'. Set NEUTRON_DIR above to its full path.")
    print("Using neutron folder:", NEUTRON_DIR)

    # Every nuclide.  To test first:  nuclides=["U-235", "Xe-135", "I-135"]   (a few seconds to minutes)
    neutron_xs_to_csv(NEUTRON_DIR, OUT, nuclides=None, rtol=1e-3)
