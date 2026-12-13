import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import Radau


def B_func(N, N_max):
  return N / N_max


def small_reactor_model(t, y, k, a1, a2, nubar, b1, b2, c, l, N_max):
  N, U, I, X, Y, Z = y
  B = B_func(N, N_max)

  dN = k * (nubar - 1) * U * N - c * X * N - l * B * N
  dU = -k * U * N
  dI = k * a1 * U * N - b1 * I
  dX = k * a2 * U * N + b1 * I - b2 * X - c * X * N
  dY = c * X * N
  dZ = b2 * X
  return [dN, dU, dI, dX, dY, dZ]


# Conditions initiales et paramètres
t0, tf = 0.0, 400000.0
U0, N0, I0, X0, Y0, Z0 = 9e20, 1e3, 0.0, 0.0, 0.0, 0.0
y0 = [N0, U0, I0, X0, Y0, Z0]

E = 0.0253
v = (1.38316e6) * np.sqrt(E)

sigma_f = 585e-24
sigma_x = 2.65e-18
k = sigma_f * v
a1, a2, nubar = 0.0628187, 0.000785125, 2.436
b1, b2 = 0.0000293060705462517, 0.0000210657421760255
c = sigma_x * v
l = k * (nubar - 1) * U0
N_max = 2.27e8

# Wrap the ODE function to bind parameters for Radau
fun = lambda t, y: small_reactor_model(
    t, y, k, a1, a2, nubar, b1, b2, c, l, N_max
)

# Initialize the Radau solver directly
solver = Radau(fun, t0, y0, tf)

# History lists
ts = [solver.t]
Ns, Us, Is, Xs, Ys, Zs = [N0], [U0], [I0], [X0], [Y0], [Z0]
Bs = [B_func(N0, N_max)]

# Set up a 2x2 grid for all 4 plots
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Simulation en direct : Empoisonnement au Xénon")

# Plot 1: Nucléides (I, X, Y, Z)
(line_I,) = ax1.plot([], [], label="I")
(line_X,) = ax1.plot([], [], label="X")
(line_Y,) = ax1.plot([], [], label="Y")
(line_Z,) = ax1.plot([], [], label="Z")
ax1.set_title("Nucléides (I, X, Y, Z)")
ax1.set_xlabel("Temps (s)")
ax1.set_ylabel("Nucléides")
ax1.legend(loc="upper left")
ax1.grid(True)

# Plot 2: Uranium (U)
(line_U,) = ax2.plot([], [], label="U", color="tab:purple")
ax2.set_title("Uranium (U)")
ax2.set_xlabel("Temps (s)")
ax2.legend(loc="upper right")
ax2.grid(True)

# Plot 3: Neutrons (N)
(line_N,) = ax3.plot([], [], label="N", color="tab:brown")
ax3.set_title("Neutrons (N)")
ax3.set_xlabel("Temps (s)")
ax3.legend(loc="upper right")
ax3.grid(True)

# Plot 4: Facteur B
(line_B,) = ax4.plot([], [], label="B", color="tab:pink")
ax4.set_title("Facteur B (N / N_max)")
ax4.set_xlabel("Temps (s)")
ax4.legend(loc="upper right")
ax4.grid(True)

# Cap maximum solver step size so Radau doesn't skip past features
solver = Radau(fun, t0, y0, tf, max_step=200.0)

dt_sim = 200.0  # ~200 frames total for tf = 400,000 -> ~12s at interval=60
target_t = t0


def update(frame):
  global target_t

  if solver.status != "running":
    ani.event_source.stop()
    return line_I, line_X, line_Y, line_Z, line_U, line_N, line_B

  target_t = min(target_t + dt_sim, tf)

  while solver.status == "running" and solver.t < target_t:
    solver.step()
    N, U, I, X, Y, Z = solver.y

    ts.append(solver.t)
    Ns.append(N)
    Us.append(U)
    Is.append(I)
    Xs.append(X)
    Ys.append(Y)
    Zs.append(Z)
    Bs.append(B_func(N, N_max))

  line_I.set_data(ts, Is)
  line_X.set_data(ts, Xs)
  line_Y.set_data(ts, Ys)
  line_Z.set_data(ts, Zs)
  line_U.set_data(ts, Us)
  line_N.set_data(ts, Ns)
  line_B.set_data(ts, Bs)

  for ax in (ax1, ax2, ax3, ax4):
    ax.relim()
    ax.autoscale_view(scalex=False, scaley=True)

  if solver.t >= tf or solver.status != "running":
    ani.event_source.stop()

  return line_I, line_X, line_Y, line_Z, line_U, line_N, line_B


ani = animation.FuncAnimation(
    fig, update, interval=10, blit=False, cache_frame_data=False
)
plt.tight_layout()
plt.show()
