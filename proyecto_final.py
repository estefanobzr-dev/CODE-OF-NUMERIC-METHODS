"""
Proyecto Final - Métodos Numéricos
Diagnóstico y simulación térmica de un reactor con sensor termopar (float32).

Componentes: A (errores/derivación), B (mínimos cuadrados + sistema lineal),
C (raíces), D (EDO), opcional (integración).  Todo con funciones propias
(eliminación gaussiana, Gauss-Jordan, bisección, Newton, Euler, Heun, RK4,
trapecio, Simpson); numpy solo se usa para arreglos y para verificar.

NOTA: el enunciado muestra el modelo de referencia como Tref = 25 + 60 e^(-1.5 t),
pero ese exponente es incompatible con la Tabla 1 (daría T(1)=38.4 °C, no 76.4 °C).
Los datos son consistentes con e^(-0.15 t) (todas las diferencias <= 0.4 °C), por lo
que se adopta K_REF = 0.15.  Cambiar K_REF para usar otro valor.
"""
import math, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
K_REF = 0.15
T0, TAMB = 85.0, 25.0

t_d = np.arange(0, 11, dtype=float)
T_d = np.array([85.2, 76.4, 69.7, 63.0, 58.2, 53.1, 49.6, 45.7, 43.3, 40.2, 38.6])
t_sub = np.array([5.0, 5.1, 5.2]); T_sub = np.array([53.1, 52.7, 52.3])

def Tref(t):  return TAMB + 60.0*np.exp(-K_REF*t)
def dTref(t): return -60.0*K_REF*np.exp(-K_REF*t)

R = {}   # resultados para el informe

# ------------------------------------------------------------------ A
def componente_A():
    ref = Tref(t_d)
    ea = np.abs(T_d-ref); er = ea/np.abs(ref); ep = 100*er
    R["A_err"] = [dict(t=float(a), T=float(b), Tref=float(c), ea=float(d), er=float(e), ep=float(f))
                  for a,b,c,d,e,f in zip(t_d,T_d,ref,ea,er,ep)]
    # derivadas progresivas
    d01 = (T_sub[1]-T_sub[0])/0.1
    d02 = (T_sub[2]-T_sub[0])/0.2
    dex = float(dTref(5.0))
    R["A_der"] = dict(d01=d01, d02=d02, exacta=dex, e01=abs(d01-dex), e02=abs(d02-dex))
    # error de truncación teórico  h/2 |T''|
    T2 = 60*K_REF**2*math.exp(-K_REF*5.0)
    R["A_der"]["trunc01"] = 0.1/2*T2; R["A_der"]["trunc02"] = 0.2/2*T2
    # float32 y redondeo a 7 cifras
    f32 = np.float32
    a32, b32 = f32(53.1), f32(52.7)
    diff32 = float(b32-a32)
    def r7(x): return float(f"{x:.7g}")
    diff7 = r7(r7(52.7)-r7(53.1))
    R["A_fp"] = dict(a32=float(a32), b32=float(b32), diff32=diff32, der32=diff32/0.1,
                     err_rep_a=abs(float(a32)-53.1), err_rep_b=abs(float(b32)-52.7),
                     diff7=diff7, der7=diff7/0.1,
                     digitos_perdidos=math.log10(53.1/0.4), eps32=float(np.finfo(np.float32).eps),
                     cota_redondeo=float(np.finfo(np.float32).eps)*53.1/0.1,
                     cota_sensor=2*0.5/0.1)
    # Monte Carlo: ruido uniforme ±0.5 sobre el modelo, derivada en t=5
    rng = np.random.default_rng(2026); N = 20000
    mc = {}
    for h in (0.1, 0.2, 1.0):
        n1 = rng.uniform(-.5,.5,N); n2 = rng.uniform(-.5,.5,N)
        d = (Tref(5+h)+n2-Tref(5)-n1)/h
        mc[f"prog_h{h}"] = dict(sesgo=float(d.mean()-dex), sd=float(d.std()), rmse=float(np.sqrt(((d-dex)**2).mean())))
    # centrada h=1 (ruido en 2 puntos, paso 2h)
    n1 = rng.uniform(-.5,.5,N); n2 = rng.uniform(-.5,.5,N)
    d = (Tref(6)+n2-Tref(4)-n1)/2.0
    mc["central_h1"] = dict(sesgo=float(d.mean()-dex), sd=float(d.std()), rmse=float(np.sqrt(((d-dex)**2).mean())))
    # polinomio cúbico ajustado a 11 datos ruidosos (se calcula con LSQ propio)
    ds = []
    for _ in range(4000):
        y = Tref(t_d)+rng.uniform(-.5,.5,11)
        c = ajustar(t_d, y, 3)[0]
        ds.append(c[1]+2*c[2]*5+3*c[3]*25)
    ds = np.array(ds); mc["cubico_ajustado"] = dict(sesgo=float(ds.mean()-dex), sd=float(ds.std()), rmse=float(np.sqrt(((ds-dex)**2).mean())))
    R["A_mc"] = mc
    # estrategias con los datos disponibles
    R["A_mit"] = dict(central_tabla1_h1=(T_d[6]-T_d[4])/2.0)
    return R

# ------------------------------------------------------------------ B
def gauss(A, b, pivoteo=True):
    A = np.array(A, float).copy(); b = np.array(b, float).copy(); n = len(b)
    for k in range(n-1):
        if pivoteo:
            p = k+np.argmax(abs(A[k:,k])); A[[k,p]] = A[[p,k]]; b[[k,p]] = b[[p,k]]
        for i in range(k+1, n):
            f = A[i,k]/A[k,k]; A[i,k:] -= f*A[k,k:]; b[i] -= f*b[k]
    x = np.zeros(n)
    for i in range(n-1,-1,-1):
        x[i] = (b[i]-A[i,i+1:]@x[i+1:])/A[i,i]
    return x

def gauss_jordan(A, b):
    n = len(b); M = np.hstack([np.array(A,float), np.array(b,float).reshape(-1,1)])
    for k in range(n):
        p = k+np.argmax(abs(M[k:,k])); M[[k,p]] = M[[p,k]]
        M[k] /= M[k,k]
        for i in range(n):
            if i != k: M[i] -= M[i,k]*M[k]
    return M[:,-1]

def ajustar(t, y, grado):
    X = np.vander(t, grado+1, increasing=True)
    A = X.T@X; b = X.T@y
    return gauss(A, b), A, b, X

def poly(c, t):  return sum(ci*t**i for i, ci in enumerate(c))
def dpoly(c, t): return sum(i*ci*t**(i-1) for i, ci in enumerate(c) if i > 0)

def lagrange(xs, ys, x):
    s = 0.0
    for i in range(len(xs)):
        L = 1.0
        for j in range(len(xs)):
            if j != i: L *= (x-xs[j])/(xs[i]-xs[j])
        s += ys[i]*L
    return s

def componente_B():
    B = {}
    for g in (2, 3):
        c, A, b, X = ajustar(t_d, T_d, g)
        cj = gauss_jordan(A, b)
        res = T_d-X@c
        ss_res = float((res**2).sum()); ss_tot = float(((T_d-T_d.mean())**2).sum())
        B[g] = dict(c=c.tolist(), A=A.tolist(), b=b.tolist(), c_gj=cj.tolist(),
                    c_numpy=np.polyfit(t_d, T_d, g)[::-1].tolist(), cond=float(np.linalg.cond(A)),
                    sse=ss_res, rmse=math.sqrt(ss_res/11), r2=1-ss_res/ss_tot,
                    T45=float(poly(c, 4.5)), rmse_ref=float(np.sqrt(((poly(c,t_d)-Tref(t_d))**2).mean())))
    B["interp_456"] = float(lagrange([4,5,6],[T_d[4],T_d[5],T_d[6]],4.5))
    B["interp_345"] = float(lagrange([3,4,5],[T_d[3],T_d[4],T_d[5]],4.5))
    B["Tref45"] = float(Tref(4.5))
    R["B"] = B
    return B

# ------------------------------------------------------------------ C
def biseccion(f, a, b, tol=1e-6, nmax=100):
    fa = f(a); it = 0; hist = []
    assert fa*f(b) < 0
    while it < nmax:
        it += 1; c = (a+b)/2; fc = f(c); hist.append(c)
        if fa*fc < 0: b = c
        else: a, fa = c, fc
        if (b-a)/2 < tol: break
    c = (a+b)/2
    return c, it, (b-a)/2, hist

def newton(f, df, x0, tol=1e-8, nmax=50):
    x = x0; hist = [x]
    for it in range(1, nmax+1):
        xn = x-f(x)/df(x); hist.append(xn)
        if abs(xn-x) < tol: return xn, it, abs(xn-x), hist
        x = xn
    return x, nmax, abs(xn-x), hist

def componente_C(c):
    f = lambda t: poly(c, t)-45.0
    df = lambda t: dpoly(c, t)
    tb, itb, eb, hb = biseccion(f, 7.0, 8.0, 1e-6)
    tn, itn, en, hn = newton(f, df, 7.0, 1e-8)
    tref = math.log(3)/K_REF   # Tref(t)=45
    # tabla de iteraciones de Newton
    R["C"] = dict(bis=dict(t=tb, it=itb, err=eb, a=7.0, b=8.0, tol=1e-6, f_a=f(7.0), f_b=f(8.0)),
                  new=dict(t=tn, it=itn, err=en, x0=7.0, tol=1e-8, hist=hn),
                  tref=tref, dif=tb-tref, pol_en_tref=float(poly(c, tref)))
    return R["C"]

# ------------------------------------------------------------------ D
def euler(f, y0, t0, tf, h):
    n = int(round((tf-t0)/h)); t = np.linspace(t0, tf, n+1); y = np.zeros(n+1); y[0] = y0
    for i in range(n): y[i+1] = y[i]+h*f(t[i], y[i])
    return t, y
def heun(f, y0, t0, tf, h):
    n = int(round((tf-t0)/h)); t = np.linspace(t0, tf, n+1); y = np.zeros(n+1); y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i]); k2 = f(t[i]+h, y[i]+h*k1); y[i+1] = y[i]+h/2*(k1+k2)
    return t, y
def rk4(f, y0, t0, tf, h):
    n = int(round((tf-t0)/h)); t = np.linspace(t0, tf, n+1); y = np.zeros(n+1); y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i]); k2 = f(t[i]+h/2, y[i]+h/2*k1)
        k3 = f(t[i]+h/2, y[i]+h/2*k2); k4 = f(t[i]+h, y[i]+h*k3)
        y[i+1] = y[i]+h/6*(k1+2*k2+2*k3+k4)
    return t, y

def estimar_k():
    z = np.log((T_d-TAMB)/60.0)
    # (1) regresión con intercepto, resuelta por ecuaciones normales
    X = np.vander(t_d, 2, increasing=True); c = gauss(X.T@X, X.T@z)
    k_int = -c[1]
    # (2) regresión forzada por el origen (T(0)=85 es condición inicial): k = -Σ t z / Σ t²
    k_org = -float((t_d*z).sum()/(t_d**2).sum())
    return k_int, k_org, c

def componente_D():
    k_int, k_org, c = estimar_k()
    k = k_org
    R["D_k"] = dict(k_int=k_int, intercepto=float(c[0]), k_org=k_org, k_usado=k, k_ref=K_REF)
    f = lambda t, T: -k*(T-TAMB)
    sols = {}; tabla = []
    exacta = lambda t: TAMB+60*np.exp(-k*t)
    for nombre, m in (("Euler", euler), ("Heun", heun), ("RK4", rk4)):
        for h in (1.0, 0.5):
            t, y = m(f, T0, 0.0, 10.0, h); sols[(nombre, h)] = (t, y)
            e_ref = np.abs(y-Tref(t)); e_an = np.abs(y-exacta(t))
            idx = [int(round(tt/h)) for tt in t_d]    # puntos que coinciden con la Tabla 1
            e_med = np.abs(y[idx]-T_d)
            tabla.append(dict(metodo=nombre, h=h, max_ref=float(e_ref.max()), fin_ref=float(e_ref[-1]),
                              max_an=float(e_an.max()), fin_an=float(e_an[-1]),
                              rmse_med=float(np.sqrt((e_med**2).mean())), T10=float(y[-1])))
    R["D_tab"] = tabla; R["D_T10_exacta"] = float(exacta(10.0)); R["D_T10_ref"] = float(Tref(10.0))
    return sols, k

# ------------------------------------------------------------------ opcional
def trapecio(x, y): return float(((y[:-1]+y[1:])/2*np.diff(x)).sum())
def simpson13(x, y):
    h = x[1]-x[0]; n = len(x)-1; assert n % 2 == 0
    return float(h/3*(y[0]+y[-1]+4*y[1:-1:2].sum()+2*y[2:-1:2].sum()))
def opcional(c):
    I_t = trapecio(t_d, T_d); I_s = simpson13(t_d, T_d)
    I_ex = 250+60/K_REF*(1-math.exp(-10*K_REF))
    # integral exacta del cúbico ajustado
    I_c = sum(ci*10**(i+1)/(i+1) for i, ci in enumerate(c))
    R["I"] = dict(trap=I_t, simp=I_s, ref=I_ex, cub=I_c, Ptrap=I_t/10, Psimp=I_s/10, Pref=I_ex/10, Pcub=I_c/10)

# ------------------------------------------------------------------ gráficas
def graficas(cB, sols, k):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3})
    tt = np.linspace(0, 10, 400)
    # Fig 1: errores
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(tt, Tref(tt), "k-", label="$T_{ref}$"); ax[0].plot(t_d, T_d, "ro", label="Medida")
    ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("T (°C)"); ax[0].legend(); ax[0].set_title("Datos vs modelo de referencia")
    ax[1].bar(t_d, T_d-Tref(t_d), color="C0"); ax[1].axhline(.5, c="r", ls="--"); ax[1].axhline(-.5, c="r", ls="--")
    ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("T medida − $T_{ref}$ (°C)"); ax[1].set_title("Residuo vs banda ±0.5 °C")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig1_errores.png", dpi=170); plt.close(fig)
    # Fig 2: derivada vs paso
    fig, ax = plt.subplots(figsize=(5, 3.4))
    mc = R["A_mc"]
    nombres = ["Prog.\nh=0.1", "Prog.\nh=0.2", "Prog.\nh=1", "Central\nh=1", "Cúbico\najustado"]
    vals = [mc["prog_h0.1"]["rmse"], mc["prog_h0.2"]["rmse"], mc["prog_h1.0"]["rmse"], mc["central_h1"]["rmse"], mc["cubico_ajustado"]["rmse"]]
    ax.bar(nombres, vals, color=["C3", "C3", "C1", "C2", "C2"]); ax.set_ylabel("RMSE de dT/dt en t=5 (°C/s)")
    ax.set_title("Monte Carlo con ruido ±0.5 °C"); ax.set_yscale("log")
    for i, v in enumerate(vals): ax.text(i, v*1.1, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2_derivada.png", dpi=170); plt.close(fig)
    # Fig 3: ajuste
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(t_d, T_d, "ko", label="Datos"); ax.plot(tt, poly(cB[2]["c"], tt), "C0-", label="Grado 2")
    ax.plot(tt, poly(cB[3]["c"], tt), "C3-", label="Grado 3"); ax.plot(tt, Tref(tt), "g--", label="$T_{ref}$ (validación)")
    ax.plot(4.5, cB[3]["T45"], "C3*", ms=11); ax.set_xlabel("t (s)"); ax.set_ylabel("T (°C)"); ax.legend(); ax.set_title("Ajuste por mínimos cuadrados")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_ajuste.png", dpi=170); plt.close(fig)
    # Fig 4: raíz
    c = cB[3]["c"]; fig, ax = plt.subplots(figsize=(6, 3.4)); tr = np.linspace(6, 9, 200)
    ax.plot(tr, poly(c, tr)-45, "C3-", label="f(t)=P3(t)−45"); ax.axhline(0, c="k", lw=.8)
    ax.plot(R["C"]["bis"]["t"], 0, "ko", label=f"raíz = {R['C']['bis']['t']:.4f} s"); ax.axvline(R["C"]["tref"], c="g", ls="--", label=f"T_ref=45: {R['C']['tref']:.4f} s")
    ax.set_xlabel("t (s)"); ax.set_ylabel("f(t) (°C)"); ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/fig4_raiz.png", dpi=170); plt.close(fig)
    # Fig 5: EDO
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for a, h in zip(ax, (1.0, 0.5)):
        a.plot(tt, Tref(tt), "k-", label="$T_{ref}$"); a.plot(t_d, T_d, "ko", mfc="none", label="Medidas")
        for (n, hh), (t, y) in sols.items():
            if hh == h: a.plot(t, y, "o--" if n == "Euler" else ("s--" if n == "Heun" else "^-"), ms=4, label=n)
        a.set_title(f"h = {h} s"); a.set_xlabel("t (s)"); a.set_ylabel("T (°C)"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_edo.png", dpi=170); plt.close(fig)
    # Fig 6: error EDO
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for (n, h), (t, y) in sols.items():
        ax.semilogy(t, np.abs(y-Tref(t))+1e-12, label=f"{n} h={h}")
    ax.set_xlabel("t (s)"); ax.set_ylabel("|T numérica − $T_{ref}$| (°C)"); ax.legend(fontsize=7, ncol=2); fig.tight_layout()
    fig.savefig(f"{OUT}/fig6_error_edo.png", dpi=170); plt.close(fig)

if __name__ == "__main__":
    componente_A(); cB = componente_B(); componente_C(cB[3]["c"])
    sols, k = componente_D(); opcional(cB[3]["c"]); graficas(cB, sols, k)
    json.dump(R, open(f"{OUT}/resultados.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o,"tolist") else str(o))
    print(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o,"tolist") else str(o)))
