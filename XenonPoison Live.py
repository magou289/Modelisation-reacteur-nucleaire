import time
import numpy as np
from scipy import constants
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider

# Paramètres du réacteur

U0, N0, I0, X0, Y0, Z0 = 9e20, 1e3, 0, 0, 0, 0

E = 0.0253
v = (1.38316e6)*np.sqrt(E)

sigma_f = 585e-24
sigma_x = 2.65e-18
k = sigma_f*v
a1, a2, nubar = 0.0628187, 0.000785125, 2.436
b1, b2 = 0.0000293060705462517, 0.0000210657421760255
c = sigma_x*v
l = k*(nubar-1)*U0
flux_cible = 5e13
N_max = flux_cible/v          # consigne nominale de N (le PID régule N autour de N_max)


# ---------------------------------------------------------------------------
# PID pour les barres de contrôle
#   On a B = 0.6 + Kp*e + Ki*∫e dt + Kd*(dérivée filtrée de N)
#   où e = (N - N_max)/N_max est l'erreur relative par rapport à la cible.
#   -> Au départ, à l'équilibre (N = N_max, U = U0, X = 0), on a B = 60 %.
#
# Près de la cible, les barres agissent sur N comme un intégrateur de gain
# G = l/0.6 (environ 2.8e5 s^-1). On calcule donc les gains du PID à partir de G,
# en choisissant la pulsation propre OMEGA_N et l'amortissement ZETA.
# Comme le PID est continu, on ajoute ses deux états au système d'EDO :
# J (l'intégrale de l'erreur) et Nf (N filtré, pour le terme dérivé).
# ---------------------------------------------------------------------------
B_REST = 0.6
G = l/0.6
OMEGA_N, ZETA = 3.0, 1.0
KP = 2*ZETA*OMEGA_N/G
KI = OMEGA_N**2/G
KD = 0.5/G
TAU_D = 0.05            # s, constante de temps du filtre pour la dérivée
E_ZONE = 0.25           # anti-windup : l'intégrale agit surtout quand on est proche de la cible
N_REF = N_max           # valeur fixe utilisée pour normaliser le terme dérivé


def commande_barres(N, J, Nf, consigne):
    """Sortie du PID : (erreur, commande brute, insertion B bornée dans [0, 1])."""
    e = (N - consigne)/consigne
    B_cmd = B_REST + KP*e + KI*J + KD*(N - Nf)/(TAU_D*N_REF)
    return e, B_cmd, np.clip(B_cmd, 0.0, 1.0)


def small_reactor_model(t, y, k, a1, a2, nubar, b1, b2, c, l, N_max):
    N, U, I, X, Y, Z, J, Nf = y

    e, B_cmd, B = commande_barres(N, J, Nf, N_max)

    dN = k*(nubar-1)*U*N - l*B*N/0.6 - c*X*N
    if N <= N0 and dN < 0:      # N0 = niveau source
        dN = 0.0
    dU = -k*U*N
    dI = k*a1*U*N - b1*I
    dX = k*a2*U*N + b1*I - b2*X - c*X*N
    dY = c*X*N
    dZ = b2*X

    # États du PID
    if (B_cmd >= 1 and e > 0) or (B_cmd <= 0 and e < 0):
        dJ = 0.0                                  
    else:
        dJ = e*np.exp(-(e/E_ZONE)**2)            
    dNf = (N - Nf)/TAU_D
    return [dN, dU, dI, dX, dY, dZ, dJ, dNf]

#Graphique Live

# ---------------------------------------------------------------------------
# Historique (tableau extensible) : lignes = t, N, U, I, X, B
# ---------------------------------------------------------------------------
class Historique:
    def __init__(self, n_lignes=6, capacite=50_000):
        self.buf = np.empty((n_lignes, capacite))
        self.n = 0

    def ajouter(self, bloc):
        m = bloc.shape[1]
        while self.n + m > self.buf.shape[1]:
            self.buf = np.concatenate([self.buf, np.empty_like(self.buf)], axis=1)
        self.buf[:, self.n:self.n + m] = bloc
        self.n += m

    def vue(self, max_pts=4000):
        pas = max(1, self.n // max_pts)
        return self.buf[:, :self.n:pas]


# ---------------------------------------------------------------------------
# État de la simulation live
# ---------------------------------------------------------------------------
etat = {
    "t": 0.0,
    "y": np.array([N0, U0, I0, X0, Y0, Z0, 0.0, N0], dtype=float),
    "consigne": N_max,
    "arret": False,
    "vitesse": 300.0,           # secondes simulées par seconde réelle
    "t_reel": time.perf_counter(),
}
N_PTS_PAR_IMAGE = 10
histo = Historique()


def enregistrer(t, y):
    """Ajoute des points à l'historique. t : (m,), y : (8, m)."""
    N, U, I, X, Y, Z, J, Nf = y
    B = commande_barres(N, J, Nf, etat["consigne"])[2]
    histo.ajouter(np.vstack([t, N, U, I, X, B]))


enregistrer(np.array([0.0]), etat["y"].reshape(-1, 1))


def avancer(_frame=None):
    """Fait avancer le réacteur du temps réel écoulé × vitesse, puis met à jour les courbes."""
    maintenant = time.perf_counter()
    dt_reel = min(maintenant - etat["t_reel"], 0.25)
    etat["t_reel"] = maintenant

    t0 = etat["t"]
    t1 = t0 + etat["vitesse"]*dt_reel
    if t1 > t0:
        t_eval = np.linspace(t0, t1, N_PTS_PAR_IMAGE + 1)[1:]
        sol = solve_ivp(
            small_reactor_model,
            (t0, t1),
            etat["y"],
            t_eval=t_eval,
            args=(k, a1, a2, nubar, b1, b2, c, l, etat["consigne"]),
            method="Radau"
        )
        if not sol.success:
            print("Échec de l'intégration :", sol.message)
            anim.event_source.stop()
            return
        enregistrer(sol.t, sol.y)
        etat["t"] = t1
        etat["y"] = sol.y[:, -1].copy()
        etat["y"][0] = max(etat["y"][0], N0)

    rafraichir_courbes()


# ---------------------------------------------------------------------------
# Graphiques
# ---------------------------------------------------------------------------
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(13, 8), sharex=True)

# Haut gauche : nucléides
(ligne_I,) = ax1.plot([], [], label="I-135")
(ligne_X,) = ax1.plot([], [], label="Xe-135")
ax1.set_title("Empoisonnement au Xénon")
ax1.set_ylabel("Nucléides")
ax1.legend(loc="upper left")
ax1.grid()

# Haut droite : uranium (axe gauche) et neutrons (axe droit)
(ligne_U,) = ax2.plot([], [], color="tab:blue", label="U")
ax2.set_ylabel("U-235", color="tab:blue")
ax2.set_ylim(0, 1.05*U0)
ax2.tick_params(axis="y", labelcolor="tab:blue")
ax2b = ax2.twinx()
(ligne_N,) = ax2b.plot([], [], color="tab:red", label="N")
ax2b.set_ylabel("N", color="tab:red")
ax2b.tick_params(axis="y", labelcolor="tab:red")
ax2.set_title("Uranium et neutrons")
ax2.legend([ligne_U, ligne_N], ["U-235", "N"], loc="best")
ax2.grid()

# Bas gauche : puissance
(ligne_P,) = ax3.plot([], [], label="Puissance")
ax3.set_title("Puissance")
ax3.set_xlabel("Temps (h)")
ax3.set_ylabel("Puissance (W)")
ax3.legend(loc="upper left")
ax3.grid()

# Bas droite : insertion des barres en pourcentage
(ligne_B,) = ax4.plot([], [], label="Barres")
ax4.set_title("Insertion des barres (PID)")
ax4.set_xlabel("Temps (h)")
ax4.set_ylabel("Barres insérées (%)")
ax4.legend(loc="upper left")
ax4.grid()

fig.tight_layout(rect=(0, 0.14, 1, 0.95))
titre = fig.suptitle("", fontsize=12)


def rafraichir_courbes():
    t, N, U, I, X, B = histo.vue()
    th = t/3600   # temps en heures
    P = k*U*N*0.2174*1.66053906892e-27*np.square(constants.c)

    ligne_I.set_data(th, I)
    ligne_X.set_data(th, X)
    ligne_U.set_data(th, U)
    ligne_N.set_data(th, N)
    ligne_P.set_data(th, P)
    ligne_B.set_data(th, B*100)

    for ax in (ax1, ax2, ax2b, ax3, ax4):
        ax.relim()
        ax.autoscale_view()
    # Axe des barres zoomé sur la plage réellement utilisée (au moins 2 points de large)
    b_min, b_max = (B*100).min(), (B*100).max()
    marge = max(1.0, 0.1*(b_max - b_min))
    centre = 0.5*(b_min + b_max)
    demi = max(1.0, 0.5*(b_max - b_min) + marge)
    ax4.set_ylim(max(-1, centre - demi), min(101, centre + demi))

    etat_txt = "RÉACTEUR ARRÊTÉ (N_max = N0)" if etat["arret"] else "Fonctionnement normal"
    titre.set_text(f"t = {etat['t']/3600:.3f} h   |   {etat_txt}")


# ---------------------------------------------------------------------------
# Commandes : bouton rouge d'arrêt + vitesse de simulation
# ---------------------------------------------------------------------------
ax_bouton = fig.add_axes([0.70, 0.03, 0.25, 0.08])
bouton = Button(ax_bouton, "ARRÊT DU RÉACTEUR", color="red", hovercolor="#c40000")
bouton.label.set_color("white")
bouton.label.set_fontweight("bold")


def style_bouton(texte, couleur, survol):
    bouton.label.set_text(texte)
    bouton.color, bouton.hovercolor = couleur, survol
    ax_bouton.set_facecolor(couleur)


def arreter_reacteur():
    etat["arret"] = True
    etat["consigne"] = N0            # N_max -> 10^3 (valeur ambiante)
    etat["y"][7] = N0                # remise à zéro du filtre dérivé (pas d'à-coup)
    style_bouton("REDÉMARRER LE RÉACTEUR", "green", "#007a00")


def redemarrer_reacteur():
    etat["arret"] = False
    etat["consigne"] = N_max         # N_max -> valeur nominale
    etat["y"][7] = etat["y"][0]
    # Initialisation de l'intégrale (transfert sans à-coup) : on la place à l'insertion
    # critique actuelle (uranium restant + xénon présent), sinon les barres resteraient
    # trop insérées pendant le pic de xénon et le réacteur ne repartirait pas.
    _, U, _, X, _, _, _, _ = etat["y"]
    B_crit = B_REST*(k*(nubar-1)*U - c*X)/l
    etat["y"][6] = (np.clip(B_crit, 0.0, 1.0) - B_REST)/KI
    style_bouton("ARRÊT DU RÉACTEUR", "red", "#c40000")


def basculer_reacteur(_event):
    if etat["arret"]:
        redemarrer_reacteur()
    else:
        arreter_reacteur()


bouton.on_clicked(basculer_reacteur)

ax_vitesse = fig.add_axes([0.12, 0.05, 0.45, 0.03])
curseur = Slider(ax_vitesse, "Vitesse ", 0, 4, valinit=np.log10(etat["vitesse"]))
curseur.valtext.set_text(f"×{etat['vitesse']:.0f}")


def changer_vitesse(val):
    etat["vitesse"] = 10**val
    curseur.valtext.set_text(f"×{10**val:.0f}")


curseur.on_changed(changer_vitesse)

etat["t_reel"] = time.perf_counter()
anim = FuncAnimation(fig, avancer, interval=40, cache_frame_data=False)
plt.show()
