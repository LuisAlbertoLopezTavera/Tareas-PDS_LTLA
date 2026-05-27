"""
Proyecto Final - Procesamiento Digital de Señales
Facultad de Ingeniería, UNAM  |  Semestre 2026-2
Filtrado de señal de voz sintética con ruido blanco gaussiano

Dependencias: numpy, scipy, matplotlib
"""

import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# ─────────────────────────────────────────────────────────────────────────────
# 0. DIRECTORIO DE SALIDA
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs("figuras", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# PARTE 1: CARGAR TU VOZ REAL (en lugar de generar señal sintética)
# ─────────────────────────────────────────────────────────────────────────────
fs, x_raw = wavfile.read("voz_original.wav")

# Convertir a float normalizado
x = x_raw.astype(float)

# Si es estéreo, tomar solo un canal
if x.ndim == 2:
    x = x[:, 0]

# Normalizar a ±1
x = x / np.max(np.abs(x))

N = len(x)
t = np.arange(N) / fs
dur = N / fs

print(f"[OK] voz_original.wav cargada  |  fs={fs} Hz  |  N={N}  |  dur={dur:.2f} s")

# ─────────────────────────────────────────────────────────────────────────────
# PARTE 2: RUIDO Y SEÑALES RUIDOSAS
# ─────────────────────────────────────────────────────────────────────────────
rng = np.random.default_rng(0)
r   = rng.standard_normal(N)
r   = r / np.max(np.abs(r))

def snr_db(s, n):
    P_s = np.mean(s**2)
    P_n = np.mean(n**2)
    return 10 * np.log10(P_s / P_n) if P_n > 0 else np.inf

alpha_A  = 0.15
alpha_B  = 0.70
x_ruid_A = x + alpha_A * r
x_ruid_B = x + alpha_B * r
snr_A    = snr_db(x, alpha_A * r)
snr_B    = snr_db(x, alpha_B * r)

for nombre, sig in [("voz_ruidosa_A.wav", x_ruid_A), ("voz_ruidosa_B.wav", x_ruid_B)]:
    sig_n = sig / np.max(np.abs(sig))
    wavfile.write(nombre, fs, (sig_n * 32767).astype(np.int16))

print(f"[OK] voz_ruidosa_A.wav  |  alpha={alpha_A}  |  SNR~{snr_A:.1f} dB")
print(f"[OK] voz_ruidosa_B.wav  |  alpha={alpha_B}  |  SNR~{snr_B:.1f} dB")

# Figura 1: Dominio del tiempo (completo + zoom)
zoom_s, zoom_e = 1.0, 1.08
fig, axes = plt.subplots(3, 2, figsize=(12, 9))
senales = [x, x_ruid_A, x_ruid_B]
titulos = ["Señal original",
           f"Caso A — ruido moderado (alpha={alpha_A})",
           f"Caso B — ruido fuerte (alpha={alpha_B})"]
colores = ["steelblue", "darkorange", "crimson"]

for i, (sig, tit, col) in enumerate(zip(senales, titulos, colores)):
    axes[i,0].plot(t, sig, color=col, linewidth=0.6)
    axes[i,0].set_title(tit, fontsize=10)
    axes[i,0].set_xlabel("Tiempo [s]"); axes[i,0].set_ylabel("Amplitud")
    axes[i,0].set_xlim(0, dur); axes[i,0].grid(True, alpha=0.4)
    mask = (t >= zoom_s) & (t <= zoom_e)
    axes[i,1].plot(t[mask]*1000, sig[mask], color=col, linewidth=0.9)
    axes[i,1].set_title(f"{tit} — zoom", fontsize=10)
    axes[i,1].set_xlabel("Tiempo [ms]"); axes[i,1].set_ylabel("Amplitud")
    axes[i,1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("figuras/fig1_tiempo.png", dpi=150, bbox_inches="tight")
plt.close()
print("[OK] figuras/fig1_tiempo.png")

# ─────────────────────────────────────────────────────────────────────────────
# PARTE 3: ANÁLISIS ESPECTRAL
# ─────────────────────────────────────────────────────────────────────────────
def espectro(sig, fs):
    X  = np.fft.fft(sig)
    w  = np.fft.fftfreq(len(X), d=1/fs)
    h  = len(X) // 2
    return w[:h], np.abs(X[:h])

w, X_orig = espectro(x,        fs)
_, X_rA   = espectro(x_ruid_A, fs)
_, X_rB   = espectro(x_ruid_B, fs)

fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
datos = [(X_orig,"Señal original","steelblue"),
         (X_rA, f"Caso A (alpha={alpha_A})","darkorange"),
         (X_rB, f"Caso B (alpha={alpha_B})","crimson")]

for ax, (Xp, tit, col) in zip(axes, datos):
    ax.plot(w, Xp, color=col, linewidth=0.7)
    ax.set_title(tit, fontsize=10)
    ax.set_ylabel("|X(f)|")
    ax.set_xlim(0, fs/2); ax.grid(True, alpha=0.4)

axes[-1].set_xlabel("Frecuencia [Hz]")
plt.tight_layout()
plt.savefig("figuras/fig2_espectro_ruidoso.png", dpi=150, bbox_inches="tight")
plt.close()
print("[OK] figuras/fig2_espectro_ruidoso.png")

# ─────────────────────────────────────────────────────────────────────────────
# PARTE 4: DISEÑO Y APLICACIÓN DEL FILTRO FIR PASA-BAJAS
# ─────────────────────────────────────────────────────────────────────────────
fc    = 3500
orden = 101                     # orden impar → fase lineal
fn    = fc / (fs / 2)
delay = orden // 2              # retardo de grupo = N//2 muestras

b = signal.firwin(orden, fn, window='hamming')

# lfilter: causal (igual que en clase). Se compensa el retardo al evaluar métricas.
y_A_full = signal.lfilter(b, 1.0, x_ruid_A)
y_B_full = signal.lfilter(b, 1.0, x_ruid_B)

# Para graficar y guardar WAV usamos la señal completa (retardo incluido)
y_A = y_A_full
y_B = y_B_full

for nombre, sig in [("voz_filtrada_A.wav", y_A), ("voz_filtrada_B.wav", y_B)]:
    sig_n = sig / np.max(np.abs(sig))
    wavfile.write(nombre, fs, (sig_n * 32767).astype(np.int16))

print("[OK] voz_filtrada_A.wav / voz_filtrada_B.wav")

# Respuesta en frecuencia del filtro
w_filt, H = signal.freqz(b, 1, worN=8192, fs=fs)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(w_filt, 20*np.log10(np.abs(H) + 1e-12), color="mediumseagreen", linewidth=1.2)
ax.axvline(fc, color="red", linestyle="--", label=f"fc = {fc} Hz")
ax.set_xlabel("Frecuencia [Hz]"); ax.set_ylabel("Ganancia [dB]")
ax.set_title("Respuesta en frecuencia — FIR pasa-bajas, ventana Hamming, orden 101")
ax.set_xlim(0, fs/2); ax.set_ylim(-80, 5); ax.grid(True, alpha=0.4); ax.legend()
plt.tight_layout()
plt.savefig("figuras/fig3_respuesta_filtro.png", dpi=150, bbox_inches="tight")
plt.close()
print("[OK] figuras/fig3_respuesta_filtro.png")

# Dominio del tiempo: filtradas vs ruidosas vs original
fig, axes = plt.subplots(2, 2, figsize=(12, 6))
for row, (ruid, filt, caso) in enumerate([(x_ruid_A, y_A,"A"), (x_ruid_B, y_B,"B")]):
    axes[row,0].plot(t, ruid, color="gray", lw=0.5, alpha=0.7, label="Ruidosa")
    axes[row,0].plot(t, filt, color="teal", lw=0.8, label="Filtrada")
    axes[row,0].plot(t, x,    color="navy", lw=0.5, alpha=0.5, label="Original")
    axes[row,0].set_title(f"Caso {caso} — señal completa")
    axes[row,0].set_xlabel("Tiempo [s]"); axes[row,0].set_ylabel("Amplitud")
    axes[row,0].legend(fontsize=8); axes[row,0].grid(True, alpha=0.4)
    mask = (t >= zoom_s) & (t <= zoom_e)
    axes[row,1].plot(t[mask]*1000, ruid[mask], color="gray", lw=0.6, alpha=0.7, label="Ruidosa")
    axes[row,1].plot(t[mask]*1000, filt[mask], color="teal", lw=1.0, label="Filtrada")
    axes[row,1].plot(t[mask]*1000, x[mask],    color="navy", lw=0.7, alpha=0.5, label="Original")
    axes[row,1].set_title(f"Caso {caso} — zoom")
    axes[row,1].set_xlabel("Tiempo [ms]"); axes[row,1].set_ylabel("Amplitud")
    axes[row,1].legend(fontsize=8); axes[row,1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("figuras/fig4_tiempo_filtrado.png", dpi=150, bbox_inches="tight")
plt.close()
print("[OK] figuras/fig4_tiempo_filtrado.png")

# Espectros ruidosa vs filtrada
fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for ax, ruid, filt, caso in [(axes[0], x_ruid_A, y_A,"A"), (axes[1], x_ruid_B, y_B,"B")]:
    _, Xr = espectro(ruid, fs)
    _, Xf = espectro(filt, fs)
    ax.plot(w, Xr, color="gray", lw=0.6, alpha=0.8, label="Ruidosa")
    ax.plot(w, Xf, color="teal", lw=0.9, label="Filtrada")
    ax.axvline(fc, color="red", linestyle="--", lw=0.8, label=f"fc={fc} Hz")
    ax.set_title(f"Caso {caso} — espectro ruidosa vs. filtrada")
    ax.set_ylabel("|X(f)|"); ax.legend(fontsize=8); ax.grid(True, alpha=0.4)
    ax.set_xlim(0, fs/2)
axes[-1].set_xlabel("Frecuencia [Hz]")
plt.tight_layout()
plt.savefig("figuras/fig5_espectro_filtrado.png", dpi=150, bbox_inches="tight")
plt.close()
print("[OK] figuras/fig5_espectro_filtrado.png")

# ─────────────────────────────────────────────────────────────────────────────
# PARTE 5: MÉTRICAS DE DESEMPEÑO
# ─────────────────────────────────────────────────────────────────────────────
def ecm(ref, est):
    return np.mean((ref - est)**2)

def snr_mejora(ref, ruid, filt):
    snr_i = snr_db(ref, ruid - ref)
    snr_o = snr_db(ref, filt - ref)
    return snr_i, snr_o, snr_o - snr_i

print("\n" + "="*55)
print("   MÉTRICAS DE DESEMPEÑO")
print("="*55)
for caso, ruid, filt_full in [("A", x_ruid_A, y_A_full), ("B", x_ruid_B, y_B_full)]:
    # Compensar retardo de grupo del filtro FIR para comparación justa
    filt_comp = filt_full[delay:]
    ref_trim  = x[:len(filt_comp)]
    ruid_trim = ruid[:len(filt_comp)]
    ecm_r = ecm(ref_trim, ruid_trim)
    ecm_f = ecm(ref_trim, filt_comp)
    snr_i, snr_o, ganancia = snr_mejora(ref_trim, ruid_trim, filt_comp)
    print(f"\n  Caso {caso}:")
    print(f"    ECM  ruidosa  vs original : {ecm_r:.6f}")
    print(f"    ECM  filtrada vs original : {ecm_f:.6f}  (reduccion {(1-ecm_f/ecm_r)*100:.1f}%)")
    print(f"    SNR  entrada  : {snr_i:.2f} dB")
    print(f"    SNR  salida   : {snr_o:.2f} dB")
    print(f"    Mejora de SNR : {ganancia:.2f} dB")

print("\n[COMPLETADO] Todas las figuras y archivos WAV generados.")

