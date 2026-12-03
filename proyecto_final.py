"""
PROYECTO FINAL - METODOS NUMERICOS (URU)
Diagnostico y simulacion termica de un reactor con sensor termopar
y adquisicion en punto flotante (IEEE 754 float32).

"""
import math
import numpy as np
import matplotlib.pyplot as plt

# ======================================================================
# DATOS
# ======================================================================
# El enunciado imprime e^(-1.5t), pero con eso T(1)=38.4 y la Tabla 1 dice 76.4.
# Con 0.15 todas las lecturas quedan a <= 0.5 C del modelo, por eso se usa K_REF = 0.15.
K_REF, T_AMB, T_0 = 0.15, 25.0, 85.0

t = np.arange(0, 11, dtype=float)                                  # Tabla 1
T = np.array([85.2, 76.4, 69.7, 63.0, 58.2, 53.1, 49.6, 45.7, 43.3, 40.2, 38.6])
T_sub = [53.1, 52.7, 52.3]                                         # Tabla 2 (t = 5.0, 5.1, 5.2)

def T_ref(x):                       # modelo de referencia (solo para validar)
    return T_AMB + (T_0 - T_AMB) * np.exp(-K_REF * x)

def dT_ref(x):
    return -(T_0 - T_AMB) * K_REF * np.exp(-K_REF * x)

def titulo(texto):
    print("\n" + "=" * 66 + "\n" + texto + "\n" + "=" * 66)

# ======================================================================
# FUNCIONES NUMERICAS (todas propias)
# ======================================================================
def gauss(A, b):
    """Eliminacion gaussiana con pivoteo parcial."""
    A, b = A.astype(float).copy(), b.astype(float).copy()
    n = len(b)
    for k in range(n - 1):
        p = k + np.argmax(np.abs(A[k:, k]))
        A[[k, p]], b[[k, p]] = A[[p, k]], b[[p, k]]
        for i in range(k + 1, n):
            f = A[i, k] / A[k, k]
            A[i, k:] -= f * A[k, k:]
            b[i] -= f * b[k]
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    return x

def gauss_jordan(A, b):
    """Gauss-Jordan con pivoteo parcial."""
    n = len(b)
    M = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    for k in range(n):
        p = k + np.argmax(np.abs(M[k:, k]))
        M[[k, p]] = M[[p, k]]
        M[k] /= M[k, k]
        for i in range(n):
            if i != k:
                M[i] -= M[i, k] * M[k]
    return M[:, -1]

def ajustar(grado, y=None):
    """Minimos cuadrados: arma (A^T A) a = A^T y y lo resuelve con Gauss."""
    y = T if y is None else y
    X = np.vander(t, grado + 1, increasing=True)
    return X.T @ X, X.T @ y, gauss(X.T @ X, X.T @ y)

def P(c, x):                        # evalua el polinomio de coeficientes c
    return sum(c[i] * x ** i for i in range(len(c)))

def lagrange(xs, ys, x):
    total = 0.0
    for i in range(len(xs)):
        L = math.prod((x - xs[j]) / (xs[i] - xs[j]) for j in range(len(xs)) if j != i)
        total += ys[i] * L
    return total

def biseccion(f, a, b, tol=1e-6):
    if f(a) * f(b) >= 0:
        raise ValueError("No hay cambio de signo en [a, b]")
    it = 0
    while (b - a) / 2 > tol:
        c = (a + b) / 2
        a, b = (a, c) if f(a) * f(c) < 0 else (c, b)
        it += 1
    return (a + b) / 2, it, (b - a) / 2

def newton(f, df, x0, tol=1e-8):
    x = x0
    for it in range(1, 50):
        dx = f(x) / df(x)
        x -= dx
        if abs(dx) < tol:
            return x, it, abs(dx)
    return x, 50, abs(dx)

def resolver_edo(metodo, h, k):
    """Resuelve dT/dt = -k (T - 25), T(0) = 85 en [0, 10] con Euler, Heun o RK4."""
    g = lambda y: -k * (y - T_AMB)
    n = int(round(10 / h))
    ts, ys = np.linspace(0, 10, n + 1), np.zeros(n + 1)
    ys[0] = T_0
    for i in range(n):
        if metodo == "Euler":
            ys[i + 1] = ys[i] + h * g(ys[i])
        elif metodo == "Heun":
            k1 = g(ys[i])
            ys[i + 1] = ys[i] + h / 2 * (k1 + g(ys[i] + h * k1))
        else:  # RK4
            k1 = g(ys[i]); k2 = g(ys[i] + h * k1 / 2)
            k3 = g(ys[i] + h * k2 / 2); k4 = g(ys[i] + h * k3)
            ys[i + 1] = ys[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return ts, ys

# ======================================================================
# COMPONENTE A: errores y diferenciacion numerica
# ======================================================================
titulo("A.1  ERRORES DE LAS MEDICIONES (Tabla 1 vs modelo de referencia)")
err_abs = np.abs(T - T_ref(t))
err_rel = err_abs / T_ref(t)
print(" t(s)  T medida   T ref    Error abs   Error rel   Error %")
for i in range(len(t)):
    print(f"{t[i]:4.0f}  {T[i]:8.1f}  {T_ref(t[i]):7.3f}  {err_abs[i]:9.3f}  {err_rel[i]:10.5f}  {err_rel[i]*100:7.3f}")
print(f"-> Error absoluto entre {err_abs.min():.2f} y {err_abs.max():.2f} C: todas las lecturas cumplen +-0.5 C")

titulo("A.2-A.3  DERIVADA EN t = 5 s (diferencias progresivas, Tabla 2)")
d_01 = (T_sub[1] - T_sub[0]) / 0.1
d_02 = (T_sub[2] - T_sub[0]) / 0.2
d_exacta = dT_ref(5.0)
print(f"Paso 0.1 s : {d_01:.3f} C/s  (error {abs(d_01 - d_exacta):.3f})")
print(f"Paso 0.2 s : {d_02:.3f} C/s  (error {abs(d_02 - d_exacta):.3f})")
print(f"Referencia : {d_exacta:.3f} C/s")
T2 = (T_0 - T_AMB) * K_REF**2 * math.exp(-K_REF * 5)
print(f"Error de truncacion teorico (dt/2)|T''|: {0.1/2*T2:.3f} (dt=0.1) y {0.2/2*T2:.3f} (dt=0.2)")
print("-> El error observado (0.25) es mayor que la truncacion: viene del ruido/resolucion de los datos.")

titulo("A.4  PUNTO FLOTANTE (float32) Y CANCELACION CATASTROFICA")
a32, b32 = np.float32(53.1), np.float32(52.7)
resta32 = float(b32 - a32)
resta7 = float(f"{52.7:.7g}") - float(f"{53.1:.7g}")
cifras = math.log10(53.1 / 0.4)
cota = float(np.finfo(np.float32).eps) * 53.1 / 0.1
print(f"53.1 en float32 = {float(a32):.8f}   52.7 en float32 = {float(b32):.8f}")
print(f"Resta float32 = {resta32:.7f}  ->  derivada = {resta32 / 0.1:.5f} C/s")
print(f"Resta con 7 cifras significativas = {resta7:.7f}")
print(f"Cifras perdidas: {cifras:.2f} de 7  (cancelacion moderada, no catastrofica)")
print(f"Error por redondeo float32: ~{cota:.1e} C/s   |   Error por el sensor: hasta {2*0.5/0.1:.0f} C/s")
print("-> La fluctuacion la causa el ruido del sensor amplificado por 1/dt, NO el float32.")

titulo("A.5  MITIGACION: simulacion Monte Carlo con ruido uniforme +-0.5 C")
rng = np.random.default_rng(2026)
N = 20000
def mc(d):  # devuelve (RMSE, sesgo) de un estimador de la derivada
    return float(np.sqrt(np.mean((d - d_exacta) ** 2))), float(np.mean(d) - d_exacta)
mc_res = {}
for h in (0.1, 0.2, 1.0):
    n1, n2 = rng.uniform(-.5, .5, N), rng.uniform(-.5, .5, N)
    mc_res[f"prog_h{h}"] = mc((T_ref(5 + h) + n2 - T_ref(5) - n1) / h)
n1, n2 = rng.uniform(-.5, .5, N), rng.uniform(-.5, .5, N)
mc_res["central_h1"] = mc((T_ref(6) + n2 - T_ref(4) - n1) / 2)
derivs = []
for _ in range(4000):
    c = ajustar(3, T_ref(t) + rng.uniform(-.5, .5, 11))[2]
    derivs.append(c[1] + 2 * c[2] * 5 + 3 * c[3] * 25)
mc_res["cubico"] = mc(np.array(derivs))
nombres = {"prog_h0.1": "Progresiva dt=0.1", "prog_h0.2": "Progresiva dt=0.2", "prog_h1.0": "Progresiva h=1",
           "central_h1": "Centrada h=1", "cubico": "Derivada del cubico ajustado"}
print(f"{'Metodo':30s}  RMSE (C/s)   Sesgo (C/s)")
for k_, (rmse, sesgo) in mc_res.items():
    print(f"{nombres[k_]:30s}  {rmse:9.2f}   {sesgo:+9.2f}")
d_cent_real = (T[6] - T[4]) / 2
print(f"Con los datos reales: centrada h=1 -> {d_cent_real:.3f} C/s (ref {d_exacta:.3f})")
print("-> Doble precision no basta; suavizar con minimos cuadrados reduce el error ~58 veces.")

# ======================================================================
# COMPONENTE B: minimos cuadrados y sistema lineal
# ======================================================================
titulo("B.1-B.3  AJUSTE POR MINIMOS CUADRADOS (grado 3)")
ATA, ATy, c3 = ajustar(3)
_, _, c2 = ajustar(2)
c3_gj = gauss_jordan(ATA, ATy)
c3_np = np.polyfit(t, T, 3)[::-1]
print("Matriz A^T A:\n", ATA.astype(int))
print("Vector A^T y:", ATy)
print("\nCoeficientes a0..a3")
print("  Eliminacion gaussiana:", np.round(c3, 6))
print("  Gauss-Jordan         :", np.round(c3_gj, 6))
print("  np.polyfit (verifica):", np.round(c3_np, 6))
print(f"\nP3(t) = {c3[0]:.5f} {c3[1]:+.5f} t {c3[2]:+.5f} t^2 {c3[3]:+.6f} t^3")
print("Grado 2: a =", np.round(c2, 5))
r2 = lambda c: 1 - np.sum((T - P(c, t)) ** 2) / np.sum((T - T.mean()) ** 2)
rm = lambda c, y: np.sqrt(np.mean((P(c, t) - y) ** 2))
print(f"R2: grado 2 = {r2(c2):.5f}, grado 3 = {r2(c3):.5f}")
print(f"RMSE vs datos: grado 2 = {rm(c2, T):.3f}, grado 3 = {rm(c3, T):.3f} C")
print(f"RMSE vs T_ref: grado 2 = {rm(c2, T_ref(t)):.3f}, grado 3 = {rm(c3, T_ref(t)):.3f} C")
print(f"Numero de condicion de A^T A (grado 3): {np.linalg.cond(ATA):.2e}")
d_cub = c3[1] + 2 * c3[2] * 5 + 3 * c3[3] * 25
print(f"Derivada del cubico en t=5: {d_cub:.3f} C/s (ref {d_exacta:.3f})")

titulo("B.4  ESTIMACION DE T(4.5 s)")
est = [("Polinomio grado 2", P(c2, 4.5)), ("Polinomio grado 3", P(c3, 4.5)),
       ("Lagrange t = 4, 5, 6", lagrange(t[4:7], T[4:7], 4.5)),
       ("Lagrange t = 3, 4, 5", lagrange(t[3:6], T[3:6], 4.5))]
for nombre, v in est:
    print(f"{nombre:22s}: {v:.3f} C   (error {v - T_ref(4.5):+.3f})")
print(f"{'Referencia T_ref(4.5)':22s}: {T_ref(4.5):.3f} C")
print("-> Se prefiere el grado 3: usa los 11 datos y promedia el ruido; Lagrange hereda el ruido de 3 lecturas.")

# ======================================================================
# COMPONENTE C: busqueda de raices
# ======================================================================
titulo("C  TIEMPO EN QUE T = 45 C  (raiz de P3(t) - 45 = 0)")
f = lambda x: P(c3, x) - 45
df = lambda x: c3[1] + 2 * c3[2] * x + 3 * c3[3] * x ** 2
print(f"f(7) = {f(7):+.3f}  y  f(8) = {f(8):+.3f}  -> cambio de signo, hay raiz en [7, 8]")
t_bis, it_bis, e_bis = biseccion(f, 7.0, 8.0)
t_new, it_new, e_new = newton(f, df, 7.0)
t_ref45 = math.log(3) / K_REF
print(f"Biseccion  [7, 8], tol 1e-6 : t = {t_bis:.6f} s  ({it_bis} iteraciones, error <= {e_bis:.1e})")
print(f"Newton     t0 = 7, tol 1e-8 : t = {t_new:.9f} s  ({it_new} iteraciones, error ~ {e_new:.1e})")
print(f"Con T_ref(t) = 45           : t = {t_ref45:.6f} s")
print(f"Diferencia con la referencia: {abs(t_new - t_ref45):.4f} s  (el sensor equivale a ~ +-{0.5/3:.2f} s)")

# ======================================================================
# COMPONENTE D: EDO
# ======================================================================
titulo("D.1  ESTIMACION DEL PARAMETRO k")
z = np.log((T - T_AMB) / (T_0 - T_AMB))
X2 = np.vander(t, 2, increasing=True)
c_int = gauss(X2.T @ X2, X2.T @ z)                 # recta con intercepto
k_est = -np.sum(t * z) / np.sum(t ** 2)            # recta por el origen (T(0)=85 es dato)
print(f"Regresion con intercepto: k = {-c_int[1]:.5f} 1/s (intercepto {c_int[0]:.1e})")
print(f"Regresion por el origen : k = {k_est:.5f} 1/s  <- se usa   (referencia: {K_REF})")

titulo("D.2-D.4  EULER, HEUN Y RK4  (h = 1 s y h = 0.5 s)")
exacta = lambda x: T_AMB + (T_0 - T_AMB) * np.exp(-k_est * x)
sols, tabla_edo = {}, []
print("Metodo   h(s)  Err.max vs T_ref  Err.max vs exacta  RMSE vs medidas  T(10)")
for m in ("Euler", "Heun", "RK4"):
    for h in (1.0, 0.5):
        ts, ys = resolver_edo(m, h, k_est)
        sols[(m, h)] = (ts, ys)
        e_ref, e_ex = np.max(np.abs(ys - T_ref(ts))), np.max(np.abs(ys - exacta(ts)))
        rmse_m = np.sqrt(np.mean((ys[::int(round(1 / h))] - T) ** 2))
        tabla_edo.append([m, h, e_ref, e_ex, rmse_m, ys[-1]])
        print(f"{m:6s}  {h:4.1f}  {e_ref:15.4f}  {e_ex:17.2e}  {rmse_m:15.3f}  {ys[-1]:6.3f}")
print(f"Referencia T(10) = {T_ref(10):.3f} C")
print("-> Al duplicar los pasos el error baja ~2 (Euler), ~4 (Heun), ~16 (RK4): ordenes 1, 2 y 4.")

# ======================================================================
# OPCIONAL: integracion numerica (temperatura promedio en [0, 10] s)
# ======================================================================
titulo("OPCIONAL  TEMPERATURA PROMEDIO EN [0, 10] s")
I_trap = 0.5 * T[0] + T[1:-1].sum() + 0.5 * T[-1]
I_simp = (T[0] + 4 * T[1:-1:2].sum() + 2 * T[2:-1:2].sum() + T[-1]) / 3
I_cub = sum(c3[i] * 10 ** (i + 1) / (i + 1) for i in range(4))
I_ref = 250 + (T_0 - T_AMB) / K_REF * (1 - math.exp(-10 * K_REF))
print("Regla          Integral    T promedio   Error vs referencia")
for nombre, I in [("Trapecio", I_trap), ("Simpson 1/3", I_simp), ("Cubico ajust.", I_cub), ("Exacta T_ref", I_ref)]:
    print(f"{nombre:14s} {I:9.3f}   {I/10:9.3f}   {(I - I_ref)/10:+9.3f}")

# ======================================================================
# GRAFICAS (Figuras 1 a 6 del informe)
# ======================================================================
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
tt = np.linspace(0, 10, 400)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))                                   # Figura 1
ax[0].plot(tt, T_ref(tt), "k-", label="$T_{ref}$"); ax[0].plot(t, T, "ro", label="Medida")
ax[0].set(xlabel="t (s)", ylabel="T (°C)", title="Datos vs modelo de referencia"); ax[0].legend()
ax[1].bar(t, T - T_ref(t)); ax[1].axhline(.5, c="r", ls="--"); ax[1].axhline(-.5, c="r", ls="--")
ax[1].set(xlabel="t (s)", ylabel="T medida − $T_{ref}$ (°C)", title="Residuo vs banda ±0.5 °C")
fig.tight_layout(); fig.savefig("figura1_datos_residuos.png", dpi=170)

fig, ax = plt.subplots(figsize=(5, 3.4))                                         # Figura 2
vals = [v[0] for v in mc_res.values()]
ax.bar(["Prog.\nh=0.1", "Prog.\nh=0.2", "Prog.\nh=1", "Central\nh=1", "Cúbico\najustado"], vals,
       color=["C3", "C3", "C1", "C2", "C2"])
ax.set_yscale("log"); ax.set(ylabel="RMSE de dT/dt en t=5 (°C/s)", title="Monte Carlo con ruido ±0.5 °C")
for i, v in enumerate(vals):
    ax.text(i, v * 1.1, f"{v:.2f}", ha="center", fontsize=9)
fig.tight_layout(); fig.savefig("figura2_montecarlo.png", dpi=170)

fig, ax = plt.subplots(figsize=(6, 3.6))                                         # Figura 3
ax.plot(t, T, "ko", label="Datos"); ax.plot(tt, P(c2, tt), label="Grado 2"); ax.plot(tt, P(c3, tt), "C3", label="Grado 3")
ax.plot(tt, T_ref(tt), "g--", label="$T_{ref}$ (validación)"); ax.plot(4.5, P(c3, 4.5), "C3*", ms=11)
ax.set(xlabel="t (s)", ylabel="T (°C)", title="Ajuste por mínimos cuadrados"); ax.legend()
fig.tight_layout(); fig.savefig("figura3_ajuste.png", dpi=170)

tr = np.linspace(6, 9, 200)                                                      # Figura 4
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(tr, f(tr), "C3", label="f(t)=P3(t)−45"); ax.axhline(0, c="k", lw=.8)
ax.plot(t_bis, 0, "ko", label=f"raíz = {t_bis:.4f} s"); ax.axvline(t_ref45, c="g", ls="--", label=f"T_ref=45: {t_ref45:.4f} s")
ax.set(xlabel="t (s)", ylabel="f(t) (°C)"); ax.legend()
fig.tight_layout(); fig.savefig("figura4_raices.png", dpi=170)

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))                                 # Figura 5
for a, h in zip(ax, (1.0, 0.5)):
    a.plot(tt, T_ref(tt), "k-", label="$T_{ref}$"); a.plot(t, T, "ko", mfc="none", label="Medidas")
    for m, mk in (("Euler", "o--"), ("Heun", "s--"), ("RK4", "^-")):
        a.plot(*sols[(m, h)], mk, ms=4, label=m)
    a.set(title=f"h = {h} s", xlabel="t (s)", ylabel="T (°C)"); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figura5_edo.png", dpi=170)

fig, ax = plt.subplots(figsize=(6, 3.4))                                         # Figura 6
for (m, h), (ts, ys) in sols.items():
    ax.semilogy(ts, np.abs(ys - T_ref(ts)) + 1e-12, label=f"{m} h={h}")
ax.set(xlabel="t (s)", ylabel="|T numérica − $T_{ref}$| (°C)"); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig("figura6_error_edo.png", dpi=170)

print("\nListo: figuras guardadas (figura1 ... figura6)")
plt.show()
