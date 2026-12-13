import numpy as np
from scipy import constants
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ---------------- Paramètres ----------------
E = 0.0253
v = 1.38316e6*np.sqrt(E)                 # cm/s
sigma_f, sigma_x = 585e-24, 2.65e-18     # cm2
k = sigma_f*v
c = sigma_x*v
a1, a2, nubar = 0.0628187, 0.000785125, 2.436
b1, b2 = 0.0000293060705462517, 0.0000210657421760255

U0, N0 = 9e20, 1e3
N_target = 2.27e8                        # flux (densité de neutrons) à maintenir

# ---------------- Barres de contrôle ----------------
R_MAX   = 0.60     # insertion maximale permise (60 %)
R_CRIT0 = 0.55     # insertion nécessaire pour être critique avec du combustible neuf
l_rod = k*(nubar-1)*U0/R_CRIT0           # absorption des barres à 100 % d'insertion (s^-1)
Kp = 0.3           # gain proportionnel (par unité de ln(N/N_target))
Ki = 3e-4          # gain intégral (s^-1)

def rod_position(N, Rint):
    e = np.log(max(N, 1e-30)/N_target)
    return float(np.clip(Rint + Kp*e, 0.0, R_MAX)), e

def reactor(t, y):
    N, U, I, X, Y, Z, Rint = y
    R, e = rod_position(N, Rint)

    dN = k*(nubar-1)*U*N - c*X*N - l_rod*R*N
    dU = -k*U*N
    dI = k*a1*U*N - b1*I
    dX = k*a2*U*N + b1*I - b2*X - c*X*N
    dY = c*X*N
    dZ = b2*X

    dRint = Ki*e
    # anti-windup : on n'intègre pas si l'intégrateur sort de [0, R_MAX]
    if (Rint <= 0 and dRint < 0) or (Rint >= R_MAX and dRint > 0):
        dRint = 0.0
    return [dN, dU, dI, dX, dY, dZ, dRint]

t0, tf = 0, 400000
t = np.linspace(t0, tf, 4000)
y0 = [N0, U0, 0, 0, 0, 0, R_CRIT0]

sol = solve_ivp(reactor, (t0, tf), y0, t_eval=t, method="Radau",
                rtol=1e-8, atol=[1e-2, 1e9, 1e6, 1e6, 1e6, 1e6, 1e-8])

N, U, I, X, Y, Z, Rint = sol.y
R = np.array([rod_position(n, r)[0] for n, r in zip(N, Rint)])
P = k*U*N*0.2174*1.66053906892e-27*constants.c**2    # W (volume = 1 cm3)

# ---------------- Graphiques ----------------
th = t/3600
fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
ax[0,0].plot(th, I, label="I"); ax[0,0].plot(th, X, label="X")
ax[0,0].plot(th, Y, label="Y"); ax[0,0].plot(th, Z, label="Z")
ax[0,0].set_ylabel("Nucléides"); ax[0,0].set_title("Empoisonnement au Xénon"); ax[0,0].legend()
ax[0,1].plot(th, R*100); ax[0,1].axhline(R_MAX*100, ls="--", c="r")
ax[0,1].set_ylabel("Insertion des barres (%)"); ax[0,1].set_title("Barres")
ax[1,0].plot(th, N); ax[1,0].set_ylabel("N (flux)"); ax[1,0].set_xlabel("Temps (h)")
ax[1,1].plot(th, P); ax[1,1].set_ylabel("Puissance (W)"); ax[1,1].set_xlabel("Temps (h)")
for a in ax.flat: a.grid()
plt.tight_layout(); plt.show()