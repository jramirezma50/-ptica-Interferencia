# Simulador del Interferómetro de Michelson

**Problema 8 — Taller 3, Óptica (3010225)**  
**Universidad Nacional de Colombia — Sede Medellín**

---

## Tabla de contenidos

1. [Descripción general](#1-descripción-general)
2. [Física del interferómetro](#2-física-del-interferómetro)
   - 2.1 [Diferencia de camino óptico](#21-diferencia-de-camino-óptico)
   - 2.2 [Fuente monocromática](#22-fuente-monocromática)
   - 2.3 [Fuente de espectro amplio (gaussiano)](#23-fuente-de-espectro-amplio-gaussiano)
   - 2.4 [Longitud de coherencia](#24-longitud-de-coherencia)
3. [Estructura del código](#3-estructura-del-código)
4. [Los cuatro paneles de la figura](#4-los-cuatro-paneles-de-la-figura)
   - 4.1 [Panel (a): Patrón completo](#41-panel-a-patrón-completo)
   - 4.2 [Panel (b): Zoom central](#42-panel-b-zoom-central)
   - 4.3 [Panel (c): Perfil perpendicular](#43-panel-c-perfil-perpendicular)
   - 4.4 [Panel (d): Envolvente de coherencia](#44-panel-d-envolvente-de-coherencia)
5. [Cómo se mide la longitud de coherencia](#5-cómo-se-mide-la-longitud-de-coherencia)
6. [Convención de anchura espectral — detalle crítico](#6-convención-de-anchura-espectral--detalle-crítico)
7. [Cómo ejecutar el programa](#7-cómo-ejecutar-el-programa)
8. [Parámetros configurables](#8-parámetros-configurables)
9. [Resultados de validación](#9-resultados-de-validación)
10. [Glosario rápido](#10-glosario-rápido)

---

## 1. Descripción general

El programa `michelson_simulador.py` simula el patrón de interferencia que vería
una cámara colocada en el puerto de salida de un interferómetro de Michelson con
haz colimado (onda plana).  Se modelan dos situaciones físicas importantes:

| Modo | Descripción física |
|------|--------------------|
| `"mono"` | Fuente láser pura (una sola frecuencia). Las franjas son perfectas y no pierden contraste. |
| `"amplio"` | Fuente con espectro gaussiano (p. ej. LED o láser multimodo). El contraste cae a cero cuando la diferencia de camino supera la longitud de coherencia. |

El espejo M₂ puede inclinarse en dos grados de libertad:

- **Ángulo cenital α_x**: genera franjas en la dirección horizontal.
- **Ángulo azimutal α_y**: rota levemente las franjas.

---

## 2. Física del interferómetro

### 2.1 Diferencia de camino óptico

En un interferómetro de Michelson con haz colimado, la luz recorre cada brazo
dos veces (ida y vuelta). Si el espejo M₂ está inclinado en ángulos pequeños
α_x y α_y respecto del plano xy, la diferencia de camino óptico (OPD) en cada
punto (x, y) del sensor es:

$$\Delta(x, y) = 2\bigl[d_0 + x\tan\alpha_x + y\tan\alpha_y\bigr]$$

- **d₀**: desbalance medio de los brazos (en metros).
- El factor **2** es el recorrido de ida y vuelta en cada brazo.
- Los términos con tan(α) crean un **cuneo de aire** equivalente: la OPD varía
  linealmente en x e y, lo que produce franjas rectas e inclinadas.

### 2.2 Fuente monocromática

Dos haces de igual amplitud E₀ y número de onda k = 2π/λ interfieren según:

$$I(x,y) = 2I_0\bigl[1 + \cos(k\,\Delta)\bigr]$$

- Los máximos ocurren donde k·Δ = 2mπ, es decir, Δ = mλ.
- Los mínimos donde Δ = (m + ½)λ.
- El contraste (visibilidad) es V = 1 en todo el sensor, independientemente
  de la OPD, porque la fuente es perfectamente coherente.

### 2.3 Fuente de espectro amplio (gaussiano)

El espectro de la fuente se modela como una distribución gaussiana en número
de onda k:

$$S(k) \propto \exp\!\left[-\frac{(k - \bar{k})^2}{2\sigma_k^2}\right]$$

donde $\bar{k} = 2\pi/\bar{\lambda}$ es el número de onda central.

La intensidad total es la **suma incoherente** sobre todas las frecuencias
espectrales:

$$I(x,y) = \int S(k)\cdot 2I_0\bigl[1 + \cos(k\,\Delta)\bigr]\,dk$$

Evaluando esta integral analíticamente (transformada de Fourier de una
gaussiana) se obtiene el modelo cerrado:

$$\boxed{I(x,y) = \bar{I}\bigl[1 + \gamma(\Delta)\cos(\bar{k}\,\Delta)\bigr]}$$

donde la **función de coherencia** (grado de coherencia parcial) es:

$$\gamma(\Delta) = \exp\!\left[-\frac{\sigma_k^2\,\Delta^2}{2}\right]
= \exp\!\left[-\left(\frac{\Delta}{l_c}\right)^2\right]$$

Esto describe el **paquete de batidos**: franjas de frecuencia espacial $\bar{k}$
moduladas por una envolvente gaussiana que decae con la OPD.

### 2.4 Longitud de coherencia

La longitud de coherencia $l_c$ es la OPD para la cual el contraste cae a 1/e.
Comparando las dos expresiones de γ se obtiene directamente:

$$\boxed{l_c = \frac{\sqrt{2}}{\sigma_k}}$$

Para convertir la anchura espectral FWHM dada en longitud de onda a $\sigma_k$:

$$\sigma_\lambda = \frac{\Delta\lambda_{\text{FWHM}}}{2\sqrt{2\ln 2}}$$

$$\sigma_k = \bar{k}\,\frac{\sigma_\lambda}{\bar{\lambda}}
           = \frac{2\pi}{\bar{\lambda}}\cdot\frac{\sigma_\lambda}{\bar{\lambda}}$$

---

## 3. Estructura del código

```
michelson_simulador.py
│
├── class Config                   ← Todos los parámetros en un solo lugar
│
├── diferencia_de_camino(X,Y,cfg)  ← Ecuación Δ(x,y) = 2[d₀ + x·tanαx + y·tanαy]
├── espectro_gaussiano(cfg)        ← Discretiza S(k), retorna ks, pesos, σk
├── lc_teorico(cfg)                ← √2/σk (∞ para mono)
├── patron_intensidad(cfg)         ← Calcula I(x,y) 2D, bifurca en mono/amplio
├── perfil_perpendicular(...)      ← Corte ⊥ a las franjas con interpolación bilineal
├── envolvente_contraste(...)      ← Ventana deslizante → V(Δ) → curve_fit → lc
│
├── generar_figura(cfg)            ← Figura 2×2, guarda PNG
└── imprimir_reporte(cfg,...)      ← Resumen en consola
```

Cada función está documentada en el código fuente con sus parámetros de
entrada, salida y la física que implementa.

---

## 4. Los cuatro paneles de la figura

### 4.1 Panel (a): Patrón completo

**¿Qué muestra físicamente?**  
El patrón de intensidad que vería el sensor de la cámara (10 mm × 10 mm).  
Con los ángulos α_x y α_y activos, las franjas son rectas e inclinadas
(franjas de Fizeau, producidas por el cuneo de aire equivalente).

- Con fuente **monocromática**: franjas de igual amplitud de borde a borde;
  contraste uniforme V = 1.
- Con fuente **de espectro amplio**: las franjas del centro (donde Δ ≈ 0)
  tienen el mayor contraste; lejos del centro la envolvente gaussiana
  atenúa progresivamente el contraste hasta que las franjas desaparecen.

El colormap **inferno** (negro → naranja → blanco) facilita ver los mínimos
(negros) y máximos (blancos).

### 4.2 Panel (b): Zoom central

**¿Qué muestra físicamente?**  
El mismo patrón, pero ampliado sobre la fracción central `zoom_frac` del
sensor (por defecto 25%, es decir 2.5 mm × 2.5 mm).

El zoom sirve para:
- Contar las franjas directamente y estimar el espaciado Λ.
- Verificar la inclinación de las franjas (dominada por α_x con un pequeño
  sesgo de α_y).
- Resolver franjas finas que el panel completo no puede mostrar a esa escala.

Un rectángulo cian en el panel (a) marca la región ampliada.

### 4.3 Panel (c): Perfil perpendicular

**¿Qué muestra físicamente?**  
La intensidad I como función de la diferencia de camino óptico Δ (en µm),
medida a lo largo de la línea **perpendicular** a las franjas (es decir,
en la dirección del gradiente de Δ).

- Con fuente **monocromática**: oscilación sinusoidal pura de amplitud
  constante, sin decaimiento.
- Con fuente **de espectro amplio**: la oscilación sinusoidal está
  envuelta en una **función de coherencia gaussiana**.  Cuando Δ ~ 0 las
  franjas son nítidas; cuando Δ ≫ l_c la señal se aplana en el valor
  medio.  Este es el **paquete de batidos** o *coherence wavepacket*.

El eje horizontal (Δ en µm) permite leer directamente cuántas longitudes de
coherencia caben en el campo de vista del sensor.

### 4.4 Panel (d): Envolvente de coherencia

**¿Qué muestra físicamente?**  
La **visibilidad local** V(Δ) = (I_max − I_min)/(I_max + I_min) estimada
mediante una ventana deslizante sobre el perfil del panel (c).

Se muestran tres curvas:
| Curva | Significado |
|-------|-------------|
| Línea roja | Teoría analítica: γ(Δ) = exp[−(Δ/l_c)²] con l_c = √2/σ_k |
| Puntos azules | Contraste medido numéricamente en cada ventana |
| Línea verde punteada | Ajuste gaussiano a los puntos azules; da l_c medido |

La leyenda muestra l_c teórico y l_c medido para comparación cuantitativa.

---

## 5. Cómo se mide la longitud de coherencia

El procedimiento completo es el siguiente:

1. **Trazar el perfil**: Se extrae I(Δ) a lo largo de la perpendicular
   a las franjas (función `perfil_perpendicular`).  
   El vector perpendicular es proporcional a (tan α_x, tan α_y).

2. **Ventana deslizante**: El perfil se divide en `n_ventanas` segmentos
   solapados.  En cada segmento se calcula:
   $$V_i = \frac{I_{\max}^{(i)} - I_{\min}^{(i)}}{I_{\max}^{(i)} + I_{\min}^{(i)}}$$

3. **Ajuste por mínimos cuadrados**: Se ajusta la función
   $V(\Delta) = \exp[-(\Delta/l_c)^2]$ a los pares $(Δ_i, V_i)$ mediante
   `scipy.optimize.curve_fit`.  El parámetro libre es $l_c$.

4. **Comparación**: Se calcula el error relativo
   $\varepsilon = |l_c^{\text{medido}} - l_c^{\text{teórico}}| / l_c^{\text{teórico}}$.

**Condición para que el ajuste sea bueno**: el rango de Δ barrido por el
sensor debe cubrir al menos 3–4 longitudes de coherencia.  El ángulo cenital
α_x = 6 mrad con L_sensor = 10 mm da Δ_max ≈ 2 × 5 mm × tan(6 mrad) ≈ 60 µm,
que cubre aproximadamente 2.3 l_c en cada dirección (4.6 l_c en total), lo
que garantiza que la envolvente gaussiana tenga datos suficientes en las colas.

---

## 6. Convención de anchura espectral — detalle crítico

Existe más de una convención para definir l_c en términos de Δλ.  Si se mezclan
convenciones se obtiene un error sistemático del 60–70%.

Este programa usa **consistentemente** la siguiente convención:

| Cantidad | Definición en este código |
|----------|---------------------------|
| $\sigma_\lambda$ | $\Delta\lambda_{\text{FWHM}} / (2\sqrt{2\ln 2})$ |
| $\sigma_k$ | $\bar{k}\,\sigma_\lambda / \bar{\lambda}$ |
| $l_c$ | $\sqrt{2}/\sigma_k$ |
| $\gamma(\Delta)$ | $\exp[-(\sigma_k^2 \Delta^2)/2] = \exp[-(\Delta/l_c)^2]$ |

La fórmula alternativa $l_c = \lambda^2/(\pi\,\Delta\lambda)$ usa una
convención donde Δλ es la anchura **integral** (no FWHM) y la envolvente
es $\text{sinc}$ en lugar de gaussiana.  **No se usa aquí.**

---

## 7. Cómo ejecutar el programa

### Requisitos

```bash
pip install numpy matplotlib scipy
```

### Modo espectro amplio (por defecto)

```bash
python michelson_simulador.py
```

Genera `michelson_patron.png` y muestra el reporte en consola.

### Modo monocromático

```bash
python michelson_simulador.py mono
```

Genera `michelson_patron_mono.png`.

---

## 8. Parámetros configurables

Todos los parámetros se editan en la clase `Config` al inicio del archivo:

| Parámetro | Valor por defecto | Descripción |
|-----------|-------------------|-------------|
| `fuente` | `"amplio"` | `"mono"` o `"amplio"` |
| `lambda_bar` | `633e-9` m | Longitud de onda central |
| `delta_lambda` | `8e-9` m | FWHM espectral (solo para `"amplio"`) |
| `N_lineas` | `512` | Puntos de discretización del espectro |
| `L_sensor` | `1.0e-2` m | Tamaño del sensor (cuadrado) |
| `N_pix` | `800` | Píxeles por lado |
| `d0` | `0.0` m | Desbalance medio de brazos |
| `alpha_x` | `6e-3` rad | Ángulo cenital (∥ franjas) |
| `alpha_y` | `5e-4` rad | Ángulo azimutal (⊥ franjas) |
| `I0` | `1.0` | Intensidad por haz (u.a.) |
| `zoom_frac` | `0.25` | Fracción del sensor para el zoom |
| `n_ventanas` | `60` | Ventanas para la estimación de contraste |

**Guía rápida de ajuste**:

- Más franjas → aumentar α_x.
- Rotar las franjas → aumentar α_y.
- Ampliar el paquete de batidos → disminuir delta_lambda (l_c más grande).
- Si el ajuste de l_c es pobre → aumentar n_ventanas o aumentar alpha_x
  para barrer más longitudes de coherencia.

---

## 9. Resultados de validación

Con la configuración por defecto (`lambda_bar = 633 nm`, `delta_lambda = 8 nm`,
`alpha_x = 6 mrad`):

| Cantidad | Valor |
|----------|-------|
| l_c teórico | 26.55 µm |
| l_c medido  | ≈ 25.4 µm |
| Error relativo | ≈ 4.5% |

El criterio de aceptación es error < 10%.

---

## 10. Glosario rápido

| Símbolo | Nombre | Unidades |
|---------|--------|----------|
| Δ | Diferencia de camino óptico (OPD) | m |
| λ̄ | Longitud de onda central | m |
| Δλ_FWHM | Anchura espectral a mitad de altura | m |
| σ_λ | Desviación estándar espectral en λ | m |
| σ_k | Desviación estándar espectral en k | rad/m |
| k̄ | Número de onda central (2π/λ̄) | rad/m |
| l_c | Longitud de coherencia temporal | m |
| γ(Δ) | Grado de coherencia (envolvente del contraste) | adim. |
| V | Visibilidad (contraste local) | adim. |
| α_x | Ángulo cenital del espejo M₂ | rad |
| α_y | Ángulo azimutal del espejo M₂ | rad |
| d₀ | Desbalance medio de brazos | m |
