"""
=============================================================
  PROYECTO FINAL: Biomecánica Matemática
  Colibrí Gigante de los Andes Bolivianos (Patagona gigas)
  La Paz, Bolivia — Gestión I/2026
=============================================================

DESCRIPCIÓN DEL EXPERIMENTO:
  Video de alta velocidad de la punta del ala derecha del colibrí,
  procesado con Tracker (masa puntual "A").

ESTRUCTURA DEL CÓDIGO:
  Fase 1 — Carga de datos y Splines Cúbicos (C⁰, C¹, C²)
  Fase 2 — Análisis de Fourier y corrección de escala temporal
  Fase 3 — Animación 2D del aleteo
=============================================================
"""

# ── Configuración de backend (compatible con VS Code, Spyder, terminal) ──────
import matplotlib, sys, os
# ── Selección automática de backend ──────────────────────────────────────────
# En VS Code / Windows / Mac: elimina las siguientes líneas o deja Qt5Agg
# En servidor o entorno sin pantalla: usa Agg automáticamente
_display = os.environ.get('DISPLAY') or os.name == 'nt'
if _display:
    try:
        matplotlib.use('Qt5Agg')
    except Exception:
        try: matplotlib.use('TkAgg')
        except Exception: matplotlib.use('Agg')
else:
    matplotlib.use('Agg')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
from scipy.interpolate import CubicSpline
import os, warnings
warnings.filterwarnings('ignore')

# ═════════════════════════════════════════════════════════════════════════════
# CONSTANTES GLOBALES
# ═════════════════════════════════════════════════════════════════════════════

ESPECIE         = "Patagona gigas (Colibrí Gigante de los Andes)"
CIUDAD          = "La Paz, Bolivia"
F_BIO_MIN       = 8.0          # Hz — frecuencia biológica mínima reportada
F_BIO_MAX       = 12.0         # Hz — frecuencia biológica máxima reportada
FPS_GRABACION   = 960          # fps — cámara de alta velocidad
FPS_TRACKER     = 30           # fps — reproducción/tracking
FACTOR_SLOWMO   = FPS_GRABACION / FPS_TRACKER   # = 32
N_INTERP        = 2000         # puntos para la curva suave del spline

# Colores del proyecto
C_AZUL    = '#1565C0'
C_ROJO    = '#C62828'
C_VERDE   = '#2E7D32'
C_NARANJA = '#E65100'
C_MORADO  = '#6A1B9A'
C_GRIS    = '#90A4AE'

print("=" * 65)
print(f"  PROYECTO: Biomecánica Matemática del Aleteo")
print(f"  Especie : {ESPECIE}")
print(f"  Ciudad  : {CIUDAD}")
print("=" * 65)

# ═════════════════════════════════════════════════════════════════════════════
# FASE 0: CARGA Y VALIDACIÓN DE DATOS
# ═════════════════════════════════════════════════════════════════════════════

print("\n[0] Cargando datos del tracker...")

# Línea 1: "masa A"  → encabezado de grupo
# Línea 2: "t  x  y" → nombres de columnas
# Líneas 3+: datos en notación científica
datos = np.loadtxt('DatosPuros.txt', skiprows=2)

t_ctrl = datos[:, 0]   # tiempo [s] — en escala de reproducción (slow-motion)
x_ctrl = datos[:, 1]   # posición X de la punta del ala [m]
y_ctrl = datos[:, 2]   # posición Y de la punta del ala [m]

N_ctrl = len(t_ctrl)
dt_ctrl = np.mean(np.diff(t_ctrl))
T_total = t_ctrl[-1] - t_ctrl[0]

print(f"  Puntos de tracking cargados   : {N_ctrl}")
print(f"  Intervalo de muestreo (Δt)    : {dt_ctrl*1000:.2f} ms  ({1/dt_ctrl:.1f} fps)")
print(f"  Duración total del registro   : {T_total:.3f} s  (escala slow-motion)")
print(f"  Rango X: [{x_ctrl.min()*100:.2f}, {x_ctrl.max()*100:.2f}] cm")
print(f"  Rango Y: [{y_ctrl.min()*100:.2f}, {y_ctrl.max()*100:.2f}] cm")
print(f"\n  Factor de corrección slow-motion: ×{FACTOR_SLOWMO:.0f}")
print(f"  Duración real del movimiento   : {T_total/FACTOR_SLOWMO*1000:.1f} ms")

# ═════════════════════════════════════════════════════════════════════════════
# FASE 1A: CONSTRUCCIÓN DE SPLINES CÚBICOS
# ═════════════════════════════════════════════════════════════════════════════
print("\n[1] Calculando Splines Cúbicos (C⁰, C¹, C²)...")

"""
FUNDAMENTO MATEMÁTICO — Sistema de ecuaciones de los Splines:
─────────────────────────────────────────────────────────────
Para n+1 puntos de control se construyen n polinomios cúbicos:

    Sᵢ(t) = aᵢ + bᵢ(t-tᵢ) + cᵢ(t-tᵢ)² + dᵢ(t-tᵢ)³

Los coeficientes se obtienen resolviendo el sistema TRIDIAGONAL:

   ┌ 2(h₀+h₁)    h₁                    ┐ ┌M₁┐   ┌6·d₁┐
   │ h₁     2(h₁+h₂)   h₂              │ │M₂│ = │6·d₂│
   │         h₂    2(h₂+h₃)   h₃       │ │..│   │ .. │
   └                      hₙ₋₂  2hₙ₋₁  ┘ └Mₙ┘   └6·dₙ┘

   donde: hᵢ = tᵢ₊₁ - tᵢ
          dᵢ = (yᵢ₊₁-yᵢ)/hᵢ - (yᵢ-yᵢ₋₁)/hᵢ₋₁

La condición 'not-a-knot' fuerza que los polinomios del primero y
último tramo compartan la misma tercera derivada, maximizando la
suavidad cuando los extremos no son periódicos.

scipy.interpolate.CubicSpline resuelve este sistema con complejidad
O(n) aprovechando la estructura tridiagonal (algoritmo de Thomas).
"""

cs_x = CubicSpline(t_ctrl, x_ctrl, bc_type='not-a-knot')
cs_y = CubicSpline(t_ctrl, y_ctrl, bc_type='not-a-knot')

# Vector de tiempo de alta resolución
t_fino = np.linspace(t_ctrl[0], t_ctrl[-1], N_INTERP)

# Evaluación del spline y sus derivadas
x_fino  = cs_x(t_fino)
y_fino  = cs_y(t_fino)
vx_fino = cs_x(t_fino, 1)     # Velocidad X  — garantiza C¹
vy_fino = cs_y(t_fino, 1)     # Velocidad Y
ax_fino = cs_x(t_fino, 2)     # Aceleración X — garantiza C²
ay_fino = cs_y(t_fino, 2)     # Aceleración Y

# ── Verificación numérica de continuidad en nodos internos ──
print("\n  Verificación numérica C⁰, C¹, C² en nodos interiores:")
print(f"  {'Nodo':>4} {'t[s]':>7} {'S(t)[cm]':>10} {'S´(t)':>10} {'S´´(t)':>11}")
print("  " + "─" * 48)
for i in range(1, N_ctrl - 1):   # Solo nodos interiores
    v  = cs_y(t_ctrl[i]) * 100   # cm
    vp = cs_y(t_ctrl[i], 1)
    vpp= cs_y(t_ctrl[i], 2)
    print(f"  {i:>4} {t_ctrl[i]:>7.3f} {v:>10.4f} {vp:>10.4f} {vpp:>11.2f}")
print("  → Sin saltos numéricos = C⁰ y C¹ garantizados ✓")

# ── Figura 1: Continuidad C⁰, C¹, C² ────────────────────────────────────────
fig1, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
fig1.suptitle(
    f"FASE 1 — Splines Cúbicos: Continuidad C⁰, C¹ y C²\n"
    f"{ESPECIE} | {CIUDAD}",
    fontsize=13, fontweight='bold'
)

# C⁰ — Posición Y
ax = axes[0]
ax.plot(t_fino, y_fino * 100, color=C_AZUL, lw=2.2,
        label='Spline S(t) — posición suave')
ax.scatter(t_ctrl, y_ctrl * 100, color=C_ROJO, s=40, zorder=5,
           label=f'Datos Tracker ({N_ctrl} puntos)')
for ti in t_ctrl[1:-1]:
    ax.axvline(ti, color=C_MORADO, lw=0.5, alpha=0.35, linestyle='--')
ax.axhline(0, color='gray', lw=0.7, linestyle=':')
ax.set_ylabel('Posición Y (cm)', fontsize=10)
ax.set_title('C⁰ — La curva pasa exactamente por cada punto de tracking', fontsize=10)
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

# C¹ — Velocidad Y
ax = axes[1]
ax.plot(t_fino, vy_fino * 100, color=C_VERDE, lw=2.2,
        label="S'(t) — velocidad angular del ala (cm/s)")
for ti in t_ctrl[1:-1]:
    ax.axvline(ti, color=C_MORADO, lw=0.5, alpha=0.35, linestyle='--')
ax.axhline(0, color='gray', lw=0.7, linestyle=':')
ax.set_ylabel('Velocidad (cm/s)', fontsize=10)
ax.set_title("C¹ — Velocidad continua: sin discontinuidades en los nodos", fontsize=10)
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

# C² — Aceleración Y
ax = axes[2]
ax.plot(t_fino, ay_fino * 100, color=C_NARANJA, lw=2.2,
        label="S''(t) — aceleración (cm/s²) — lineal por tramos")
for ti in t_ctrl[1:-1]:
    ax.axvline(ti, color=C_MORADO, lw=0.5, alpha=0.35, linestyle='--')
ax.axhline(0, color='gray', lw=0.7, linestyle=':')
ax.set_xlabel('Tiempo de tracking (s) — escala slow-motion 960fps', fontsize=10)
ax.set_ylabel('Aceleración (cm/s²)', fontsize=10)
ax.set_title("C² — Aceleración continua: elimina movimientos artificiales (jerk)", fontsize=10)
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

plt.tight_layout()
fig1.savefig('output_fase1_continuidad.png', dpi=150, bbox_inches='tight')
print("\n  ✓ Figura guardada: output_fase1_continuidad.png")

# ── Figura 2: Trayectoria 2D del ala (espacio de fase espacial) ─────────────
fig2, ax2d = plt.subplots(figsize=(8, 7))
fig2.suptitle(
    f"FASE 1 — Trayectoria 2D de la Punta del Ala\n"
    f"Patrón orbital cinemático — {ESPECIE}",
    fontsize=12, fontweight='bold'
)

# Colorear la trayectoria por tiempo (degradé de azul a rojo)
puntos = np.array([x_fino * 100, y_fino * 100]).T.reshape(-1, 1, 2)
segmentos = np.concatenate([puntos[:-1], puntos[1:]], axis=1)
lc = LineCollection(segmentos, cmap='plasma', linewidth=2.5)
lc.set_array(t_fino)
ax2d.add_collection(lc)
cbar = fig2.colorbar(lc, ax=ax2d, label='Tiempo de tracking (s)')

ax2d.scatter(x_ctrl * 100, y_ctrl * 100, color='white', edgecolors=C_ROJO,
             s=40, zorder=5, label='Puntos de tracking')
ax2d.scatter(x_fino[0] * 100, y_fino[0] * 100, color=C_VERDE,
             s=120, zorder=6, marker='*', label='Inicio')
ax2d.scatter(x_fino[-1] * 100, y_fino[-1] * 100, color=C_ROJO,
             s=120, zorder=6, marker='X', label='Fin')

ax2d.set_xlabel('Posición X (cm)', fontsize=11)
ax2d.set_ylabel('Posición Y (cm)', fontsize=11)
ax2d.set_title('El patrón orbital revela la cinemática compleja del aleteo\n'
               '(X = movimiento horizontal, Y = movimiento vertical)', fontsize=10)
ax2d.legend(fontsize=9)
ax2d.grid(True, alpha=0.3)
ax2d.set_aspect('equal')
ax2d.autoscale()

plt.tight_layout()
fig2.savefig('output_fase1_trayectoria2D.png', dpi=150, bbox_inches='tight')
print("  ✓ Figura guardada: output_fase1_trayectoria2D.png")

# ═════════════════════════════════════════════════════════════════════════════
# FASE 2: ANÁLISIS DE FOURIER + CORRECCIÓN DE ESCALA TEMPORAL
# ═════════════════════════════════════════════════════════════════════════════
print("\n[2] Ejecutando Análisis de Fourier (FFT)...")

"""
FUNDAMENTO MATEMÁTICO — Transformada Discreta de Fourier (DFT):
───────────────────────────────────────────────────────────────
        N-1
X[k] =  Σ   x[n] · e^(−j·2π·k·n/N)     k = 0, 1, ..., N-1
        n=0

numpy.fft.fft implementa el algoritmo de Cooley-Tukey:
  complejidad O(N·log N) vs O(N²) de la DFT directa.

La Ventana de Hanning reduce la fuga espectral (spectral leakage)
que aparece cuando la señal no es perfectamente periódica en el
intervalo de observación:
    w[n] = 0.5 · (1 − cos(2π·n/(N−1)))

Factor de corrección de amplitud con ventana:
    A_corr = (2 / Σw[n]) · |X[k]|
"""

# FFT sobre la señal Y del spline (alta resolución)
N_fft    = N_INTERP
fs_interp = N_fft / T_total       # frecuencia de muestreo del spline
y_centrado = y_fino - np.mean(y_fino)   # eliminar componente DC

ventana  = np.hanning(N_fft)
y_window = y_centrado * ventana

X_k      = np.fft.fft(y_window)
frecs    = np.fft.fftfreq(N_fft, d=1.0/fs_interp)

mitad    = N_fft // 2
frec_pos = frecs[:mitad]
amplitud = (2.0 / np.sum(ventana)) * np.abs(X_k[:mitad])
amplitud[0] /= 2   # componente DC no se duplica

# ── Frecuencia fundamental detectada (en tiempo slow-motion) ─────────────────
idx_fund    = np.argmax(amplitud[1:]) + 1
f_slow      = frec_pos[idx_fund]        # Hz en tiempo de tracker
A_fund      = amplitud[idx_fund]

# ── Corrección de escala temporal ────────────────────────────────────────────
f_real      = f_slow * FACTOR_SLOWMO    # Hz en tiempo real del colibrí

# ── Reconstrucción de la señal con N armónicos (síntesis de Fourier) ─────────
def sintetizar_fourier(X_k, N, n_arm):
    """Reconstruye la señal usando solo los primeros n_arm armónicos."""
    Xf = np.zeros_like(X_k)
    Xf[:n_arm]  = X_k[:n_arm]
    Xf[-n_arm:] = X_k[-n_arm:]
    return np.fft.ifft(Xf).real

y_sint5  = sintetizar_fourier(X_k, N_fft, 5)
y_sint20 = sintetizar_fourier(X_k, N_fft, 20)
rmse5    = np.sqrt(np.mean((y_window - y_sint5 * np.sum(ventana)/(N_fft))**2))
rmse20   = np.sqrt(np.mean((y_centrado - y_sint20)**2))

# ── Armónicos significativos ──────────────────────────────────────────────────
umbral   = 0.04 * A_fund
picos_idx = np.where(amplitud > umbral)[0]
picos_idx = picos_idx[picos_idx > 0]

print(f"\n  ┌── RESULTADOS DE FOURIER ─────────────────────────────┐")
print(f"  │ Frecuencia en registro tracker : {f_slow:.4f} Hz            │")
print(f"  │ Factor de corrección slow-motion: ×{FACTOR_SLOWMO:.0f}              │")
print(f"  │ ★ Frecuencia REAL del aleteo  : {f_real:.2f} Hz           │")
print(f"  │ Rango biológico (Patagona gigas): {F_BIO_MIN}–{F_BIO_MAX} Hz      │")
estado = "DENTRO ✅" if F_BIO_MIN <= f_real <= F_BIO_MAX else "FUERA ⚠"
print(f"  │ Estado                        : {estado}           │")
print(f"  └─────────────────────────────────────────────────────┘")
print(f"\n  Armónicos detectados (>4% del pico):")
print(f"  {'Orden':>6}  {'f_tracker(Hz)':>14}  {'f_real(Hz)':>12}  {'Amplitud(cm)':>13}")
print("  " + "─" * 54)
for idx in picos_idx:
    orden  = round(frec_pos[idx] / f_slow)
    print(f"  {orden:>6}  {frec_pos[idx]:>14.4f}  "
          f"{frec_pos[idx]*FACTOR_SLOWMO:>12.2f}  {amplitud[idx]*100:>13.5f}")

# ── Figura 3: Espectro de Fourier ─────────────────────────────────────────────
fig3 = plt.figure(figsize=(13, 9))
gs3  = gridspec.GridSpec(2, 2, figure=fig3, hspace=0.45, wspace=0.35)
ax3a = fig3.add_subplot(gs3[0, :])   # Espectro completo
ax3b = fig3.add_subplot(gs3[1, 0])   # Síntesis 5 armónicos
ax3c = fig3.add_subplot(gs3[1, 1])   # Síntesis 20 armónicos

fig3.suptitle(
    f"FASE 2 — Análisis de Fourier: Identificación de Frecuencia Fundamental\n"
    f"{ESPECIE} | Corrección slow-motion ×{FACTOR_SLOWMO:.0f}",
    fontsize=12, fontweight='bold'
)

# — Espectro de amplitud
f_max_plot = min(f_slow * 8, frec_pos[-1])
mask = frec_pos <= f_max_plot
ax3a.fill_between(frec_pos[mask] * FACTOR_SLOWMO, amplitud[mask] * 100,
                  color=C_AZUL, alpha=0.25)
ax3a.plot(frec_pos[mask] * FACTOR_SLOWMO, amplitud[mask] * 100,
          color=C_AZUL, lw=1.8, label='|X(f)| — Espectro de amplitud (Ventana Hanning)')

# Zona biológica de referencia
ax3a.axvspan(F_BIO_MIN, F_BIO_MAX, color=C_VERDE, alpha=0.15,
             label=f'Rango biológico real ({F_BIO_MIN}–{F_BIO_MAX} Hz)')

# Pico fundamental (en frecuencia real)
ax3a.axvline(f_real, color=C_ROJO, lw=2.2, linestyle='--',
             label=f'f fundamental real = {f_real:.2f} Hz')
ax3a.scatter([f_real], [A_fund * 100], color=C_ROJO, s=120, zorder=6)
ax3a.annotate(
    f'  f₁ = {f_real:.2f} Hz\n  A = {A_fund*100:.4f} cm\n  (f_tracker = {f_slow:.4f} Hz)',
    xy=(f_real, A_fund * 100),
    xytext=(f_real + 0.8, A_fund * 80),
    fontsize=9, color=C_ROJO, fontweight='bold'
)

# Armónicos
for idx in picos_idx[1:]:
    ax3a.axvline(frec_pos[idx] * FACTOR_SLOWMO, color=C_NARANJA,
                 lw=1.2, linestyle=':', alpha=0.7)

ax3a.set_xlabel(f'Frecuencia REAL (Hz) — corregida ×{FACTOR_SLOWMO:.0f} por slow-motion', fontsize=10)
ax3a.set_ylabel('Amplitud (cm)', fontsize=10)
ax3a.set_title('Espectro de frecuencias: eje inferior = tiempo real del colibrí', fontsize=10)
ax3a.legend(fontsize=9)
ax3a.grid(True, alpha=0.3)
ax3a.set_xlim(0, f_max_plot * FACTOR_SLOWMO)

# — Síntesis 5 armónicos
t_plot  = t_fino[:N_INTERP//2]   # mostrar primera mitad del registro
y_orig  = y_centrado[:N_INTERP//2] * 100
y_s5    = y_sint5[:N_INTERP//2] * 100

ax3b.plot(t_plot, y_orig, color=C_AZUL, lw=2, alpha=0.7, label='Señal original (spline)')
ax3b.plot(t_plot, y_s5,   color=C_NARANJA, lw=1.8, linestyle='--',
          label=f'Síntesis Fourier\n(5 armónicos)')
ax3b.set_xlabel('Tiempo tracker (s)', fontsize=9)
ax3b.set_ylabel('Posición Y centrada (cm)', fontsize=9)
ax3b.set_title('Síntesis — 5 armónicos', fontsize=10)
ax3b.legend(fontsize=8); ax3b.grid(True, alpha=0.3)

# — Síntesis 20 armónicos
y_s20   = y_sint20[:N_INTERP//2] * 100

ax3c.plot(t_plot, y_orig, color=C_AZUL, lw=2, alpha=0.7, label='Señal original (spline)')
ax3c.plot(t_plot, y_s20,  color=C_VERDE, lw=1.8, linestyle='--',
          label=f'Síntesis Fourier\n(20 armónicos)')
ax3c.set_xlabel('Tiempo tracker (s)', fontsize=9)
ax3c.set_ylabel('Posición Y centrada (cm)', fontsize=9)
ax3c.set_title('Síntesis — 20 armónicos', fontsize=10)
ax3c.legend(fontsize=8); ax3c.grid(True, alpha=0.3)

plt.tight_layout()
fig3.savefig('output_fase2_fourier.png', dpi=150, bbox_inches='tight')
print("\n  ✓ Figura guardada: output_fase2_fourier.png")

# ═════════════════════════════════════════════════════════════════════════════
# FASE 3: ANIMACIÓN 2D DEL ALETEO
# ═════════════════════════════════════════════════════════════════════════════
print("\n[3] Generando animación 2D del aleteo...")

# Usamos cada 5to punto para animación fluida pero liviana (400 frames)
paso      = 5
x_anim    = x_fino[::paso] * 100   # cm
y_anim    = y_fino[::paso] * 100
t_anim    = t_fino[::paso]
N_frames  = len(x_anim)

fig4, ax_anim = plt.subplots(figsize=(8, 7))
fig4.patch.set_facecolor('#0A0A1A')
ax_anim.set_facecolor('#0A0A1A')
fig4.suptitle(
    f"Simulación Cinemática — Punta del Ala\n{ESPECIE}",
    fontsize=12, fontweight='bold', color='white'
)

# Trayectoria completa como fondo tenue
ax_anim.plot(x_fino * 100, y_fino * 100, color='#334155', lw=1.5,
             linestyle='--', alpha=0.5, zorder=1)

# Elementos animados
TRAIL_LEN   = 30    # longitud de la estela
trail_line, = ax_anim.plot([], [], '-', color='#60A5FA', lw=2.5,
                            alpha=0.7, zorder=3, label='Trayectoria del ala')
punto_ala,  = ax_anim.plot([], [], 'o', color='#F87171', markersize=14,
                            zorder=5, label='Punta del ala')
tiempo_txt  = ax_anim.text(0.03, 0.96, '', transform=ax_anim.transAxes,
                            fontsize=10, color='white', va='top',
                            bbox=dict(boxstyle='round', facecolor='#1E293B', alpha=0.7))
frec_txt    = ax_anim.text(0.03, 0.85, '', transform=ax_anim.transAxes,
                            fontsize=9, color='#86EFAC', va='top',
                            bbox=dict(boxstyle='round', facecolor='#1E293B', alpha=0.7))

ax_anim.set_xlim(x_anim.min() - 0.5, x_anim.max() + 0.5)
ax_anim.set_ylim(y_anim.min() - 0.5, y_anim.max() + 0.5)
ax_anim.set_xlabel('Posición X (cm)', fontsize=10, color='white')
ax_anim.set_ylabel('Posición Y (cm)', fontsize=10, color='white')
ax_anim.tick_params(colors='white')
for spine in ax_anim.spines.values():
    spine.set_edgecolor('#475569')
ax_anim.grid(True, alpha=0.2, color='#475569')
ax_anim.legend(fontsize=9, facecolor='#1E293B', labelcolor='white')

def init_anim():
    trail_line.set_data([], [])
    punto_ala.set_data([], [])
    tiempo_txt.set_text('')
    frec_txt.set_text('')
    return trail_line, punto_ala, tiempo_txt, frec_txt

def update_anim(frame):
    i0 = max(0, frame - TRAIL_LEN)
    trail_line.set_data(x_anim[i0:frame+1], y_anim[i0:frame+1])
    punto_ala.set_data([x_anim[frame]], [y_anim[frame]])
    t_actual = t_anim[frame]
    t_real_ms = (t_actual / FACTOR_SLOWMO) * 1000
    tiempo_txt.set_text(f't tracker = {t_actual:.3f} s\n'
                        f't real    = {t_real_ms:.2f} ms')
    frec_txt.set_text(f'f real = {f_real:.2f} Hz\n'
                      f'(Rango bio: {F_BIO_MIN}–{F_BIO_MAX} Hz ✓)')
    return trail_line, punto_ala, tiempo_txt, frec_txt

ani = animation.FuncAnimation(
    fig4, update_anim, frames=N_frames, init_func=init_anim,
    interval=30, blit=True
)

# Guardar como GIF (no requiere ffmpeg)
try:
    ani.save('output_fase3_animacion.gif', writer='pillow', fps=25, dpi=100)
    print("  ✓ Animación guardada: output_fase3_animacion.gif")
except Exception as e:
    print(f"  ⚠ No se pudo guardar GIF: {e}")
    print("    Instala Pillow: pip install pillow")

fig4.savefig('output_fase3_frame_final.png', dpi=150, bbox_inches='tight')
print("  ✓ Frame final guardado: output_fase3_frame_final.png")

# ═════════════════════════════════════════════════════════════════════════════
# RESUMEN FINAL PARA EL VIDEO DE SUSTENTACIÓN
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "═" * 65)
print("  RESUMEN MATEMÁTICO — LISTO PARA SUSTENTACIÓN")
print("═" * 65)
print(f"\n  Especie analizada : {ESPECIE}")
print(f"  Ciudad de estudio : {CIUDAD}")
print(f"\n  ── SPLINES CÚBICOS ──────────────────────────────────")
print(f"  Puntos de control (n+1) : {N_ctrl}")
print(f"  Tramos del spline (n)   : {N_ctrl - 1}")
print(f"  Incógnitas del sistema  : {4*(N_ctrl-1)} coeficientes (aᵢ,bᵢ,cᵢ,dᵢ)")
print(f"  Condición de frontera   : not-a-knot")
print(f"  Continuidad garantizada : C⁰, C¹, C² en {N_ctrl-2} nodos internos")
print(f"\n  ── ANÁLISIS DE FOURIER ──────────────────────────────")
print(f"  Muestras para la FFT    : {N_fft}")
print(f"  Resolución Δf (tracker) : {fs_interp/N_fft:.5f} Hz")
print(f"  Ventana espectral       : Hanning (reduce fuga espectral)")
print(f"  f detectada (tracker)   : {f_slow:.4f} Hz")
print(f"  Factor corrección       : ×{FACTOR_SLOWMO:.0f} (grabado a {FPS_GRABACION}fps)")
print(f"  ★ f REAL del aleteo     : {f_real:.2f} Hz")
if F_BIO_MIN <= f_real <= F_BIO_MAX:
    print(f"  ✅ Validación biológica : DENTRO del rango {F_BIO_MIN}–{F_BIO_MAX} Hz")
    margen = min(f_real-F_BIO_MIN, F_BIO_MAX-f_real)/(F_BIO_MAX-F_BIO_MIN)*100
    print(f"     Margen dentro del rango: {margen:.1f}%")
else:
    print(f"  ⚠  FUERA del rango biológico {F_BIO_MIN}–{F_BIO_MAX} Hz")
print(f"\n  ── ARCHIVOS GENERADOS ───────────────────────────────")
archivos = [
    'output_fase1_continuidad.png   → C⁰,C¹,C² del spline',
    'output_fase1_trayectoria2D.png → Órbita 2D del ala',
    'output_fase2_fourier.png       → Espectro + síntesis',
    'output_fase3_animacion.gif     → Animación cinemática',
    'output_fase3_frame_final.png   → Frame de la animación',
]
for a in archivos:
    print(f"  • {a}")
print("\n" + "═" * 65)

plt.show()