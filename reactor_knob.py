"""Interactive xenon-poisoning reactor with a rod-control knob (Python + matplotlib only).

Knob: drag with the mouse, scroll over it, or use the arrow keys.
  Manual mode : knob = rod insertion (0-60 %, clockwise = rods in)
  Auto mode   : knob = power setpoint (rods move by themselves, max 60 %)
Model: same ODEs as XenonPoison.py, 1 cm^3 core, fast neutron dynamics solved quasi-statically.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, RadioButtons
from matplotlib.patches import Circle

# ---------------- Physics ----------------
v = 1.38316e6*np.sqrt(0.0253)
k, c = 585e-24*v, 2.65e-18*v
a1, a2, nub = 0.0628187, 0.000785125, 2.436
b1, b2 = 2.93060705462517e-5, 2.10657421760255e-5
U0, Nmax = 9e20, 2.27e8
lfb = k*(nub-1)*U0              # self-limiting feedback strength (s^-1)
lrod = lfb/0.5                  # rods fully shut down a fresh core at 50 % insertion
EF = 0.2174*1.66053906892e-27*299792458.0**2   # J per fission
RMAX = 0.60                     # rod insertion limit

def n_of(R, U, X):              # quasi-static power level N/Nmax
    return max(0.0, (k*(nub-1)*U - c*X - lrod*R)/lfb)

def deriv(y, R):
    U, I, X, Y, Z = y
    N = n_of(R, U, X)*Nmax
    f = k*U*N
    return np.array([-f, a1*f-b1*I, a2*f+b1*I-b2*X-c*X*N, c*X*N, b2*X])

def rk4(y, R, h):
    k1 = deriv(y, R); k2 = deriv(y+h/2*k1, R)
    k3 = deriv(y+h/2*k2, R); k4 = deriv(y+h*k3, R)
    return y + h/6*(k1+2*k2+2*k3+k4)

class Sim:
    def __init__(self):
        self.y = np.array([U0, 0, 0, 0, 0.0]); self.R = RMAX; self.t = 0.0
        self.mode = "manual"; self.kv = 1.0; self.rate = 0.005; self.acc = 0.0
        self.hist = []
    def read(self):
        U, I, X = self.y[:3]; n = n_of(self.R, U, X)
        return dict(n=n, W=k*U*n*Nmax*EF, xw=c*X/lfb*100, U=U, I=I, X=X)
    def step(self, sim_dt):
        ns = max(1, int(np.ceil(sim_dt/30))); h = sim_dt/ns
        for _ in range(ns):
            n = n_of(self.R, self.y[0], self.y[2]); lim = self.rate*h
            if self.mode == "manual":
                dR = self.kv*RMAX - self.R
            else:
                dR = 1.5e-3*(n - self.kv)*h
            self.R = min(RMAX, max(0.0, self.R + max(-lim, min(lim, dR))))
            self.y = rk4(self.y, self.R, h); self.t += h; self.acc += h
            if self.acc >= 120:
                self.acc = 0; m = self.read()
                self.hist.append((self.t/3600, m["n"]*100, self.R*100, m["xw"]))
        if self.rate > 0.005 and self.R >= RMAX-1e-6: self.rate = 0.005
        if len(self.hist) > 6000: del self.hist[:1000]

S = Sim()
SPEEDS = {"1 min/s": 60, "10 min/s": 600, "1 h/s": 3600, "6 h/s": 21600}
speed = [600]; paused = [False]

# ---------------- Figure ----------------
fig = plt.figure(figsize=(12, 6.8)); fig.canvas.manager.set_window_title("Xenon reactor control")
axk = fig.add_axes([0.03, 0.40, 0.28, 0.52]); axk.set_aspect("equal"); axk.axis("off")
axk.set_xlim(-1.35, 1.35); axk.set_ylim(-1.35, 1.35)
for i in range(11):
    a = np.radians(-135+27*i)
    axk.plot([1.05*np.sin(a), 1.25*np.sin(a)], [1.05*np.cos(a), 1.25*np.cos(a)], color="gray", lw=2)
axk.add_patch(Circle((0, 0), 0.95, fc="#e4e2da", ec="gray", lw=2))
ptr, = axk.plot([0, 0], [0.45, 0.85], color="teal", lw=6, solid_capstyle="round")
ktxt = axk.text(0, -1.3, "", ha="center", va="top", fontsize=18, weight="bold")
klab = axk.text(0, 1.38, "", ha="center", va="bottom", fontsize=9, color="dimgray")

axc = fig.add_axes([0.40, 0.12, 0.57, 0.38])
axc.set_xlim(0, 48); axc.set_ylim(0, 100); axc.grid(alpha=.3)
axc.set_xlabel("Simulated time (h)"); axc.set_ylabel("%")
lp, = axc.plot([], [], color="tab:blue", lw=2, label="Power %")
lr, = axc.plot([], [], color="tab:orange", lw=2, label="Rod insertion %")
lx, = axc.plot([], [], color="tab:purple", lw=2, label="Xenon worth %")
lsp = axc.axhline(0, color="k", ls="--", alpha=.5, label="Setpoint (auto)"); lsp.set_visible(False)
axc.legend(loc="upper right", fontsize=8, ncol=2)

axs = fig.add_axes([0.40, 0.55, 0.57, 0.38]); axs.axis("off")
stat = axs.text(0, 1, "", va="top", family="monospace", fontsize=11)

axm = fig.add_axes([0.03, 0.22, 0.14, 0.12]); radio_m = RadioButtons(axm, ["Manual rods", "Auto power"])
axv = fig.add_axes([0.18, 0.18, 0.13, 0.16]); radio_s = RadioButtons(axv, list(SPEEDS), active=1)
bs = Button(fig.add_axes([0.03, 0.08, 0.08, 0.06]), "SCRAM", color="#f1a5a5")
bp = Button(fig.add_axes([0.12, 0.08, 0.08, 0.06]), "Pause")
br = Button(fig.add_axes([0.21, 0.08, 0.08, 0.06]), "Reset")

def set_knob(x):
    S.kv = min(1.0, max(0.0, x))
    ptr.set_data([0, 0], [0.45, 0.85])
    ang = np.radians(-135+270*S.kv)
    ptr.set_data([0.45*np.sin(ang), 0.85*np.sin(ang)], [0.45*np.cos(ang), 0.85*np.cos(ang)])
    man = S.mode == "manual"
    ktxt.set_text(f"{S.kv*(RMAX if man else 1)*100:.0f}%")
    klab.set_text("Rod insertion (clockwise = in)" if man else "Power setpoint (rods automatic)")

def set_mode(m):
    S.mode = m; n = n_of(S.R, S.y[0], S.y[2])
    set_knob(S.R/RMAX if m == "manual" else n)

drag = [False]
def on_press(e):
    if e.inaxes is axk and e.xdata is not None: drag[0] = True; on_move(e)
def on_move(e):
    if drag[0] and e.inaxes is axk and e.xdata is not None:
        a = np.degrees(np.arctan2(e.xdata, e.ydata)); set_knob((np.clip(a, -135, 135)+135)/270)
def on_release(e): drag[0] = False
def on_scroll(e):
    if e.inaxes is axk: set_knob(S.kv + 0.01*np.sign(e.step))
def on_key(e):
    d = {"up": .01, "right": .01, "down": -.01, "left": -.01, "pageup": .1, "pagedown": -.1}.get(e.key)
    if d: set_knob(S.kv + d)
for ev, fn in [("button_press_event", on_press), ("motion_notify_event", on_move),
               ("button_release_event", on_release), ("scroll_event", on_scroll), ("key_press_event", on_key)]:
    fig.canvas.mpl_connect(ev, fn)

def scram(_): S.mode = "manual"; radio_m.set_active(0); set_knob(1.0); S.rate = 0.05
def pause(_): paused[0] = not paused[0]; bp.label.set_text("Resume" if paused[0] else "Pause")
def reset(_):
    global S
    S = Sim(); radio_m.set_active(0); set_knob(1.0)
bs.on_clicked(scram); bp.on_clicked(pause); br.on_clicked(reset)
radio_m.on_clicked(lambda lab: set_mode("manual" if lab.startswith("Manual") else "auto"))
radio_s.on_clicked(lambda lab: speed.__setitem__(0, SPEEDS[lab]))

def status(m):
    if m["n"] <= 0: return "Subcritical: rods hold the core shut down. Turn the knob counter-clockwise to start up."
    if S.mode == "auto" and S.R <= 0 and m["n"] < S.kv-.01: return "XENON PIT: rods fully out, setpoint unreachable. Wait for xenon to decay."
    if S.mode == "auto" and S.R >= RMAX: return "Rods at the 60 % limit."
    if m["xw"] > 8: return "Heavy xenon poisoning (post power-reduction peak)."
    return "Reactor running."

def update(_):
    if not paused[0]: S.step(0.05*speed[0])
    m = S.read(); t = S.t
    d, h, mi = int(t//86400), int(t % 86400//3600), int(t % 3600//60)
    stat.set_text(f"Power        {m['W']:8.0f} W  ({m['n']*100:5.1f} %)\n"
                  f"Rods in      {S.R*100:8.1f} %   (limit 60 %)\n"
                  f"Xenon worth  {m['xw']:8.1f} %\n"
                  f"Xe-135       {m['X']:8.2e} atoms\n"
                  f"I-135        {m['I']:8.2e} atoms\n"
                  f"Fuel left    {m['U']/U0*100:8.2f} %\n"
                  f"Sim time     {d}d {h}h {mi}m\n\n{status(m)}")
    if S.hist:
        H = np.array(S.hist)
        lp.set_data(H[:, 0], H[:, 1]); lr.set_data(H[:, 0], H[:, 2]); lx.set_data(H[:, 0], H[:, 3])
    x1 = max(48, t/3600); axc.set_xlim(x1-48, x1)
    lsp.set_visible(S.mode == "auto"); lsp.set_ydata([S.kv*100]*2)
    return lp, lr, lx, lsp, stat, ptr, ktxt, klab

set_knob(1.0)
anim = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)

if __name__ == "__main__":
    plt.show()
