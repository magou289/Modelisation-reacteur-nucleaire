import numpy as np
from scipy import constants
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt


def B_func(N,N_max):
    return N/N_max*0.01


def small_reactor_model(t, y, k, a1, a2, nubar, b1, b2, c, l, N_max):
    N, U, I, X, Y, Z = y

    B = B_func(N,N_max)

    dN = k*(nubar-1)*U*N - c*X*N - l*B*N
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
fig1, ax1 = plt.subplots()

ax1.plot(t, I, label="I")
ax1.plot(t, X, label="X")
ax1.plot(t, Y, label="Y")
ax1.plot(t, Z, label="Z")
#plt.plot(t, B, label="B")

ax1.set_title("Empoisonnement au Xénon")
ax1.set_xlabel("Temps")
ax1.set_ylabel("Nucléides")
ax1.legend()
ax1.grid()

fig2, ax2 = plt.subplots()
ax2.plot(t, U, label="U")
ax2.legend()
ax2.grid()
fig3, ax3 = plt.subplots()
ax3.plot(t, N, label="N")
ax3.legend()
ax3.grid()
fig4, ax4 = plt.subplots()
ax4.plot(t, B, label="B")
ax4.legend()
ax4.grid()
P= k*U*N*0.2174*1.66053906892e-27*np.square(constants.c)
fig5, ax5 = plt.subplots()
ax5.plot(t, P, label="Power")
ax5.legend()
ax5.grid()


plt.show()
