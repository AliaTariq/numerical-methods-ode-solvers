"""
Project 1: Numerical solution of ODEs - Euler, Heun (RK2), RK4 with error comparison
Test problem: y' = y - t^2 + 1, y(0) = 0.5  ->  exact: y = (t+1)^2 - 0.5 e^t
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def f(t, y):
    return y - t**2 + 1

def exact(t):
    return (t + 1)**2 - 0.5 * np.exp(t)

def euler(f, t0, y0, T, n):
    t = np.linspace(t0, T, n + 1); h = t[1] - t[0]
    y = np.zeros(n + 1); y[0] = y0
    for i in range(n):
        y[i+1] = y[i] + h * f(t[i], y[i])
    return t, y

def heun(f, t0, y0, T, n):  # RK2
    t = np.linspace(t0, T, n + 1); h = t[1] - t[0]
    y = np.zeros(n + 1); y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h, y[i] + h * k1)
        y[i+1] = y[i] + h * (k1 + k2) / 2
    return t, y

def rk4(f, t0, y0, T, n):
    t = np.linspace(t0, T, n + 1); h = t[1] - t[0]
    y = np.zeros(n + 1); y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h/2, y[i] + h*k1/2)
        k3 = f(t[i] + h/2, y[i] + h*k2/2)
        k4 = f(t[i] + h, y[i] + h*k3)
        y[i+1] = y[i] + h * (k1 + 2*k2 + 2*k3 + k4) / 6
    return t, y

methods = {"Euler": euler, "Heun (RK2)": heun, "RK4": rk4}
t0, y0, T = 0.0, 0.5, 2.0

# --- Plot 1: solutions with n = 5 (coarse) ---
tt = np.linspace(t0, T, 400)
plt.figure(figsize=(7, 4.5))
plt.plot(tt, exact(tt), "k", lw=2, label="Exact")
for name, m in methods.items():
    t, y = m(f, t0, y0, T, 5)
    plt.plot(t, y, "o--", label=f"{name} (n=5)")
plt.xlabel("t"); plt.ylabel("y"); plt.title("Solutions with step h = 0.4")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("p1_solutions.png", dpi=150); plt.close()

# --- Error table + convergence order ---
ns = [10, 20, 40, 80, 160, 320]
errs = {name: [] for name in methods}
for n in ns:
    for name, m in methods.items():
        t, y = m(f, t0, y0, T, n)
        errs[name].append(abs(y[-1] - exact(T)))   # global error at t = T

print(f"{'n':>5} {'h':>8} " + " ".join(f"{k:>14}" for k in methods))
for i, n in enumerate(ns):
    print(f"{n:>5} {T/n:>8.4f} " + " ".join(f"{errs[k][i]:>14.3e}" for k in methods))

print("\nEstimated order of convergence (log2 of error ratio):")
for name in methods:
    e = np.array(errs[name])
    print(f"  {name:12s}", np.round(np.log2(e[:-1] / e[1:]), 2))

# --- Plot 2: error vs h (log-log) ---
hs = [T / n for n in ns]
plt.figure(figsize=(7, 4.5))
for name in methods:
    plt.loglog(hs, errs[name], "o-", label=name)
plt.xlabel("step size h"); plt.ylabel("|error| at t = 2")
plt.title("Error comparison (slopes = order 1, 2, 4)")
plt.legend(); plt.grid(alpha=.3, which="both"); plt.tight_layout()
plt.savefig("p1_error_comparison.png", dpi=150); plt.close()
print("\nSaved: p1_solutions.png, p1_error_comparison.png")
