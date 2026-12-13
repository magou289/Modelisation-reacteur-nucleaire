import numpy as np
from scipy import constants
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


def B_func(N,N_max):
    return N/N_max*0.6


def small_reactor_model(t, y, k, a1, a2, nubar, b1, b2, c, l, N_max):
    N, U, I, X, Y, Z = y

    B = B_func(N,N_max)

    dN = k*(nubar-1)*U*N - c*X*N - l*B*N/0.6
    dU = -k*U*N
    dI = k*a1*U*N - b1*I
    dX = k*a2*U*N + b1*I - b2*X - c*X*N
    dY = c*X*N
    dZ = b2*X
    return [dN, dU, dI, dX, dY, dZ]


# Conditions initiales et paramètres
t0, tf = 0, 400000
t = np.linspace(t0, tf, 400000)

U0, N0, I0, X0, Y0, Z0 = 9e20, 1e3, 0, 0, 0, 0
y0 = [N0, U0, I0, X0, Y0, Z0]

E = 0.0253
v = (1.38316e6)*np.sqrt(E)

sigma_f = 585e-24
sigma_x = 2.65e-18
k = sigma_f*v
a1, a2, nubar = 0.0628187, 0.000785125, 2.436
b1, b2 = 0.0000293060705462517,0.0000210657421760255
c = sigma_x*v
l = k*(nubar-1)*U0
N_max = 2.27e8


# Résoudre les EDO
sol = solve_ivp(
    small_reactor_model,
    (t0, tf),
    y0,
    t_eval=t,
    args=(k, a1, a2, nubar, b1, b2, c, l, N_max),
    method="Radau"
)

N, U, I, X, Y, Z = sol.y

B = B_func(N,N_max)

# Graphiques
th = t/3600   # temps en heures

fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

# Haut gauche : nucléides
ax1.plot(th, I, label="I")
ax1.plot(th, X, label="X")
#ax1.plot(th, Y, label="Y")
#ax1.plot(th, Z, label="Z")
ax1.set_title("Empoisonnement au Xénon")
ax1.set_ylabel("Nucléides")
ax1.legend()
ax1.grid()

# Haut droite : uranium (axe gauche) et neutrons (axe droit)
ax2.plot(th, U, color="tab:blue", label="U")
ax2.set_ylabel("U", color="tab:blue")
ax2.set_ylim(0, 1.05*U0)
ax2.tick_params(axis="y", labelcolor="tab:blue")
ax2b = ax2.twinx()
ax2b.plot(th, N, color="tab:red", label="N")
ax2b.set_ylabel("N", color="tab:red")
ax2b.tick_params(axis="y", labelcolor="tab:red")
ax2.set_title("Uranium et neutrons")
h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2b.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="best")
ax2.grid()

# Bas gauche : puissance
P = k*U*N*0.2174*1.66053906892e-27*np.square(constants.c)
ax3.plot(th, P, label="Puissance")
ax3.set_title("Puissance")
ax3.set_xlabel("Temps (h)")
ax3.set_ylabel("Puissance (W)")
ax3.legend()
ax3.grid()

# Bas droite : insertion des barres en pourcentage
ax4.plot(th, B*100, label="B")
ax4.set_ylim(0, 100)
ax4.set_title("Insertion des barres")
ax4.set_xlabel("Temps (h)")
ax4.set_ylabel("Barres insérées (%)")
ax4.legend()
ax4.grid()

fig.tight_layout()
plt.show()
