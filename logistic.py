import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def logistic(t, y, r, K):
    N = y[0]
    dN = r * N * (1 - N/K)
    return [dN]

t0, tf = 0, 40
t = np.linspace(t0, tf, 30000)


E = 0.0253
v = (1.38316e6)*np.sqrt(E)
sigma_f = 585e-24
k = sigma_f*v
nubar = 2.436

N_max = 2.27e8

r = k*(nubar-1)*9e15
K = N_max
N0 = 1e3
y0 = [N0]

sol = solve_ivp(
    logistic,
    (t0, tf),
    y0,
    t_eval=t,
    args=(r, K),
    method="Radau"
)

N = sol.y[0]

fig, ax = plt.subplots()
ax.plot(t, N, label="N(t)")
ax.axhline(K, color="red", linestyle="--", label="Carrying capacity")
ax.set_xlabel("Time")
ax.set_ylabel("Population")
ax.legend()
ax.grid()

plt.show()