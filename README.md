# 🦅 Biomecánica Matemática del Colibrí Gigante de los Andes
### *Patagona gigas* — La Paz, Bolivia · Gestión I/2026

<div align="center">

[![Ver video de sustentación](https://img.shields.io/badge/▶_Ver_Video_de_Sustentación-YouTube-FF0000?style=for-the-badge&logo=youtube)](https://youtu.be/VbEAlUsg8_4)

</div>

---

> **¿De qué trata esto?**
> Tomamos un video a 960 fps del aleteo del *Patagona gigas* — el colibrí más grande del mundo, nativo de La Paz — extrajimos las coordenadas de la punta del ala con Tracker, y reconstruimos ese movimiento con matemáticas puras: **Splines Cúbicos** para la curva suave y **Análisis de Fourier** para identificar la frecuencia real de aleteo.

---

## 📁 Estructura del proyecto

```
├── ProyectoCompleto.py              ← código principal (todo en un script)
├── DatosPuros.txt                   ← coordenadas (t, x, y) exportadas desde Tracker
│
├── output_fase1_continuidad.png     ← gráficas C⁰, C¹ y C² del spline
├── output_fase1_trayectoria2D.png   ← órbita elíptica de la punta del ala
├── output_fase2_fourier.png         ← espectro FFT + síntesis de armónicos
├── output_fase3_animacion.gif       ← animación cinemática del aleteo
└── output_fase3_frame_final.png     ← frame estático de la animación
```

---

## ⚙️ Requisitos e instalación

**Python 3.8 o superior.** Instalá las dependencias con:

```bash
pip install numpy matplotlib scipy pillow
```

Luego ejecutá el script:

```bash
python ProyectoCompleto.py
```

El script genera automáticamente todos los archivos de salida en la misma carpeta.

---

## 🔬 ¿Qué hace el código, fase por fase?

### Fase 0 — Carga de datos
Lee `DatosPuros.txt`, que contiene **87 puntos de control** con el tiempo (en escala slow-motion), la posición X y la posición Y de la punta del ala derecha del colibrí, exportados directamente desde **Tracker**.

---

### Fase 1 — Splines Cúbicos

Con los 87 puntos se construyen **86 polinomios cúbicos**, uno por cada tramo:

$$S_i(t) = a_i + b_i(t - t_i) + c_i(t - t_i)^2 + d_i(t - t_i)^3$$

Los coeficientes se obtienen resolviendo un **sistema de ecuaciones tridiagonal** con condición de frontera `not-a-knot`, usando el algoritmo de Thomas con complejidad O(n):

$$\begin{pmatrix} 2(h_0+h_1) & h_1 & & \\ h_1 & 2(h_1+h_2) & h_2 & \\ & \ddots & \ddots & \ddots \end{pmatrix} \begin{pmatrix} M_1 \\ M_2 \\ \vdots \end{pmatrix} = \begin{pmatrix} 6d_1 \\ 6d_2 \\ \vdots \end{pmatrix}$$

El resultado garantiza tres propiedades de continuidad:

| Condición | Qué garantiza |
|-----------|---------------|
| **C⁰** | La curva pasa exactamente por cada punto de Tracker |
| **C¹** | La velocidad es continua — sin cambios bruscos de dirección |
| **C²** | La aceleración es continua — sin movimientos artificiales (*jerk*) |

La trayectoria 2D revela el patrón característico del *hovering*: la punta del ala describe una **órbita elíptica inclinada**, no un simple movimiento vertical.

---

### Fase 2 — Análisis de Fourier

Se aplica la **Transformada Rápida de Fourier (FFT)** sobre la señal Y interpolada (2000 muestras), con **ventana de Hanning** para reducir la fuga espectral:

$$X[k] = \sum_{n=0}^{N-1} x[n] \cdot e^{-j 2\pi k n / N}$$

Como el video fue grabado a **960 fps** y reproducido/trackeado a **30 fps**, la frecuencia detectada en escala tracker se corrige con el factor:

$$f_{\text{real}} = f_{\text{tracker}} \times \frac{960}{30} = f_{\text{tracker}} \times 32$$

La frecuencia fundamental resultante cae dentro del **rango biológico documentado para el *Patagona gigas*: 8 – 12 Hz**, validando el modelo matemáticamente.

La síntesis inversa con **5 armónicos** ya captura la forma general de la señal; con **20 armónicos** la reconstrucción es prácticamente perfecta — señal de baja complejidad espectral, coherente con el vuelo estacionario.

---

### Fase 3 — Animación

Se genera un GIF animado de 400 frames evaluando directamente los splines. Cada fotograma es calculado matemáticamente — no dibujado a mano. La animación muestra la trayectoria continua con una estela de 30 puntos y el tiempo real corregido por el factor slow-motion.

---

## 📊 Archivos de salida generados

| Archivo | Contenido |
|---------|-----------|
| `output_fase1_continuidad.png` | Tres paneles: posición (C⁰), velocidad (C¹) y aceleración (C²) del spline |
| `output_fase1_trayectoria2D.png` | Órbita elíptica de la punta del ala con degradé temporal |
| `output_fase2_fourier.png` | Espectro FFT con pico fundamental, rango biológico y síntesis de armónicos |
| `output_fase3_animacion.gif` | Animación cinemática del aleteo (fondo oscuro, estela azul) |
| `output_fase3_frame_final.png` | Frame estático de la animación |

---

## 🐦 Contexto biológico

| Parámetro | Valor |
|-----------|-------|
| Especie | *Patagona gigas* — Colibrí Gigante de los Andes |
| Ciudad | La Paz, Bolivia |
| Frecuencia de aleteo documentada | 8 – 12 Hz (vuelo estacionario) |
| Velocidad de grabación | 960 fps |
| Escala de reproducción/tracking | 30 fps (factor slow-motion: ×32) |
| Puntos de control extraídos | 87 coordenadas (t, x, y) |
| Tramos del spline | 86 polinomios cúbicos |

---

## 📚 Referencias

- Altshuler, D.L. & Dudley, R. (2003). *Kinematics of hovering hummingbird flight along simulated and natural elevational gradients.* Journal of Experimental Biology, 206.
- de Boor, C. (1978). *A Practical Guide to Splines.* Springer.
- Cooley, J.W. & Tukey, J.W. (1965). *An algorithm for the machine calculation of complex Fourier series.* Mathematics of Computation, 19(90).
- Software de tracking: **Tracker** — physlets.org/tracker

---

<div align="center">
  <sub>Proyecto Final · Métodos Numéricos · Universidad Mayor de San Andrés · La Paz, Bolivia · 2026</sub>
</div>