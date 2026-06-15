"""
Simulador del Interferometro de Michelson
==========================================
Problema 8 - Taller 3, Optica (3010225)
Universidad Nacional de Colombia - Sede Medellin

Simula el patron de interferencia visto por una camara, con:
  - Haz colimado (onda plana)
  - Fuente monocromatica o de espectro amplio (gaussiano)
  - Espejo M2 inclinado en dos grados de libertad: cenital (alpha_x) y
    azimutal (alpha_y)
  - Opcion de zoom sobre la region central del sensor
  - Corte perpendicular a las franjas para medir la longitud de coherencia

Dependencias: numpy, matplotlib, scipy
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # backend no interactivo; guarda en disco
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import curve_fit
import os
import sys

# ===========================================================================
# CLASE DE CONFIGURACION  (editar aqui todos los parametros)
# ===========================================================================
class Config:
    """
    Todos los parametros del simulador en un solo lugar.
    Cambiar fuente a "mono" para fuente monocromatica o "amplio" para
    espectro gaussiano.
    """
    # --- Fuente ---
    fuente        = "amplio"     # "mono" | "amplio"
    lambda_bar    = 633e-9       # m, longitud de onda central (He-Ne)
    delta_lambda  = 8e-9         # m, FWHM espectral (solo para "amplio")
    N_lineas      = 512          # numero de longitudes de onda en el espectro

    # --- Geometria del sensor ---
    L_sensor      = 1.0e-2      # m, lado del sensor cuadrado (10 mm)
    N_pix         = 800          # pixeles por lado

    # --- Interferometro ---
    d0            = 0.0          # m, desbalance medio de brazos
    alpha_x       = 6e-3        # rad, inclinacion cenital (genera franjas horiz)
    alpha_y       = 5e-4        # rad, inclinacion azimutal
    I0            = 1.0          # intensidad por haz (u.a.)

    # --- Visualizacion ---
    zoom_frac     = 0.25         # fraccion del sensor para el zoom (central)
    fig_nombre    = "michelson_patron.png"

    # --- Ventana deslizante para contraste ---
    n_ventanas    = 60           # numero de ventanas en el perfil

# ===========================================================================
# FUNCIONES FISICAS
# ===========================================================================

def diferencia_de_camino(X, Y, cfg):
    """
    Diferencia de camino optico (OPD) en cada pixel del sensor.

    El factor 2 proviene del recorrido de ida y vuelta en cada brazo.
    La inclinacion del espejo M2 introduce un cuneo de aire equivalente:

        Delta(x, y) = 2 * [d0 + x*tan(alpha_x) + y*tan(alpha_y)]

    Parametros
    ----------
    X, Y : ndarray 2D  [m]  mallas de coordenadas del sensor
    cfg  : Config

    Retorna
    -------
    Delta : ndarray 2D  [m]
    """
    Delta = 2.0 * (cfg.d0 + X * np.tan(cfg.alpha_x) + Y * np.tan(cfg.alpha_y))
    return Delta


def espectro_gaussiano(cfg):
    """
    Discretiza el espectro gaussiano S(k) centrado en kbar.

    Convencion de anchura:
        S(k) ~ exp[-(k - kbar)^2 / (2*sigma_k^2)]
        sigma_lam = delta_lambda_FWHM / (2*sqrt(2*ln2))
        sigma_k   = kbar * sigma_lam / lambda_bar    [propagacion de errores]

    Retorna
    -------
    ks      : ndarray 1D  [rad/m]  vectores de onda muestreados
    pesos   : ndarray 1D           pesos normalizados (suman 1)
    sigma_k : float                anchura espectral en k  [rad/m]
    """
    kbar      = 2.0 * np.pi / cfg.lambda_bar
    sigma_lam = cfg.delta_lambda / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    sigma_k   = kbar * sigma_lam / cfg.lambda_bar

    # Rango: +/- 4 sigma_k alrededor de kbar
    k_min = kbar - 4.0 * sigma_k
    k_max = kbar + 4.0 * sigma_k
    ks    = np.linspace(k_min, k_max, cfg.N_lineas)
    S     = np.exp(-0.5 * ((ks - kbar) / sigma_k) ** 2)
    pesos = S / S.sum()
    return ks, pesos, sigma_k


def lc_teorico(cfg):
    """
    Longitud de coherencia teorica [m].

    Para fuente monocromatica: infinita.
    Para espectro gaussiano con sigma_k:

        lc = sqrt(2) / sigma_k

    Esta definicion es CONSISTENTE con la envolvente:
        gamma(Delta) = exp[-(sigma_k^2 * Delta^2)/2] = exp[-(Delta/lc)^2]

    NOTA: NO usar lc = lambda^2/(pi*delta_lambda); esa formula usa una
    convencion de anchura diferente y genera una discrepancia del ~60%.
    """
    if cfg.fuente == "mono":
        return np.inf
    _ks, _w, sigma_k = espectro_gaussiano(cfg)
    return np.sqrt(2.0) / sigma_k


def patron_intensidad(cfg):
    """
    Calcula el patron de intensidad 2D sobre el sensor.

    Para fuente monocromatica:
        I = 2*I0 * (1 + cos(k*Delta))

    Para fuente de espectro amplio: suma incoherente sobre S(k):
        I = sum_i  pesos_i * 2*I0 * (1 + cos(k_i * Delta))

    Retorna
    -------
    x, y    : ndarray 1D  [m]
    X, Y    : ndarray 2D  [m]  mallas
    Delta   : ndarray 2D  [m]
    I       : ndarray 2D  [u.a.]
    """
    x = np.linspace(-cfg.L_sensor / 2.0, cfg.L_sensor / 2.0, cfg.N_pix)
    y = np.linspace(-cfg.L_sensor / 2.0, cfg.L_sensor / 2.0, cfg.N_pix)
    X, Y   = np.meshgrid(x, y)
    Delta  = diferencia_de_camino(X, Y, cfg)

    if cfg.fuente == "mono":
        k = 2.0 * np.pi / cfg.lambda_bar
        I = 2.0 * cfg.I0 * (1.0 + np.cos(k * Delta))
    else:
        ks, pesos, _sigma_k = espectro_gaussiano(cfg)
        I = np.zeros_like(Delta)
        for ki, wi in zip(ks, pesos):
            I += wi * 2.0 * cfg.I0 * (1.0 + np.cos(ki * Delta))

    return x, y, X, Y, Delta, I


def perfil_perpendicular(x, y, I, Delta, cfg):
    """
    Extrae el perfil de intensidad a lo largo de una linea
    PERPENDICULAR a las franjas.

    La normal a las franjas (gradiente de Delta) apunta en la direccion:
        n = (2*tan(alpha_x), 2*tan(alpha_y))  [normalizado]

    Se muestrea desde el centro del sensor hasta el borde, usando
    interpolacion bilineal (RegularGridInterpolator).

    Retorna
    -------
    Delta_perfil : ndarray 1D  [m]   OPD a lo largo del corte
    I_perfil     : ndarray 1D        intensidad correspondiente
    """
    # Vector unitario perpendicular a las franjas
    nx = np.tan(cfg.alpha_x)
    ny = np.tan(cfg.alpha_y)
    norm = np.sqrt(nx**2 + ny**2)
    nx /= norm
    ny /= norm

    # Longitud maxima del corte: hasta el borde del sensor
    L_max = cfg.L_sensor / 2.0 * 0.95
    t = np.linspace(-L_max, L_max, 5 * cfg.N_pix)

    xs_corte = nx * t
    ys_corte = ny * t

    # Interpolador bilineal sobre la malla regular
    interp_I = RegularGridInterpolator(
        (y, x), I, method="linear", bounds_error=False, fill_value=np.nan
    )
    puntos = np.column_stack([ys_corte, xs_corte])
    I_perfil = interp_I(puntos)

    # OPD correspondiente al corte
    Delta_perfil = 2.0 * (
        cfg.d0
        + xs_corte * np.tan(cfg.alpha_x)
        + ys_corte * np.tan(cfg.alpha_y)
    )

    # Filtrar NaNs en los bordes
    validos      = ~np.isnan(I_perfil)
    Delta_perfil = Delta_perfil[validos]
    I_perfil     = I_perfil[validos]

    # Ordenar por Delta creciente
    orden        = np.argsort(Delta_perfil)
    return Delta_perfil[orden], I_perfil[orden]


def envolvente_contraste(Delta_perfil, I_perfil, cfg):
    """
    Estima la envolvente del contraste (visibilidad local) mediante una
    ventana deslizante:
        V = (Imax - Imin) / (Imax + Imin)

    Luego ajusta V(Delta) ~ exp[-(Delta/lc)^2] con curve_fit para obtener
    lc_medido.

    Retorna
    -------
    Delta_cent  : ndarray 1D  centros de las ventanas [m]
    V_ventana   : ndarray 1D  visibilidades por ventana
    lc_medido   : float       [m] longitud de coherencia medida
    popt        : parametros del ajuste [lc_fit]
    """
    n     = len(Delta_perfil)
    n_ven = cfg.n_ventanas
    paso  = n // n_ven

    Delta_cent = []
    V_ventana  = []

    for i in range(n_ven):
        i0 = i * paso
        i1 = min(i0 + paso, n)
        seg_D = Delta_perfil[i0:i1]
        seg_I = I_perfil[i0:i1]
        if len(seg_I) < 4:
            continue
        Imax = seg_I.max()
        Imin = seg_I.min()
        denom = Imax + Imin
        if denom > 1e-12:
            V = (Imax - Imin) / denom
        else:
            V = 0.0
        Delta_cent.append(seg_D.mean())
        V_ventana.append(V)

    Delta_cent = np.array(Delta_cent)
    V_ventana  = np.array(V_ventana)

    # Funcion de ajuste: envolvente gaussiana
    def gaussiana(d, lc):
        return np.exp(-(d / lc) ** 2)

    # Usar solo puntos con V > 0.05 para el ajuste
    mask  = V_ventana > 0.05
    if mask.sum() < 3:
        mask = np.ones_like(V_ventana, dtype=bool)

    try:
        popt, _ = curve_fit(
            gaussiana,
            Delta_cent[mask],
            V_ventana[mask],
            p0=[lc_teorico(cfg) if cfg.fuente != "mono" else 1e-5],
            maxfev=10000
        )
        lc_medido = abs(popt[0])
    except RuntimeError:
        lc_medido = np.nan
        popt      = [np.nan]

    return Delta_cent, V_ventana, lc_medido, popt


# ===========================================================================
# VISUALIZACION
# ===========================================================================

def generar_figura(cfg):
    """
    Genera la figura de 2x2 paneles y la guarda en disco.

    Panel (a): Patron completo de la camara
    Panel (b): Zoom central (zoom_frac del sensor)
    Panel (c): Perfil perpendicular I vs Delta [um]
    Panel (d): Contraste medido + curva teorica + ajuste, con lc en leyenda
    """
    print("Calculando patron de intensidad...")
    x, y, X, Y, Delta, I = patron_intensidad(cfg)

    print("Calculando perfil perpendicular...")
    Delta_perf, I_perf = perfil_perpendicular(x, y, I, Delta, cfg)

    lc_teo = lc_teorico(cfg)

    if cfg.fuente == "amplio":
        print("Ajustando envolvente de contraste...")
        D_cent, V_ven, lc_med, popt = envolvente_contraste(Delta_perf, I_perf, cfg)
    else:
        lc_med = np.inf
        D_cent = np.array([0.0])
        V_ven  = np.array([1.0])
        popt   = [np.inf]

    # --- Conversion a mm y um para ejes ---
    x_mm   = x * 1e3
    y_mm   = y * 1e3
    extent = [x_mm[0], x_mm[-1], y_mm[0], y_mm[-1]]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        "Simulador Interferometro de Michelson\n"
        f"Fuente: {'monocromatica' if cfg.fuente=='mono' else 'espectro amplio'}  |  "
        f"lambda = {cfg.lambda_bar*1e9:.1f} nm  |  "
        f"alpha_x = {np.degrees(cfg.alpha_x)*1e3:.1f} mrad  |  "
        f"alpha_y = {np.degrees(cfg.alpha_y)*1e3:.2f} mrad",
        fontsize=11, fontweight="bold"
    )

    # ---- Panel (a): patron completo ----
    ax = axes[0, 0]
    im = ax.imshow(
        I, extent=extent, origin="lower", cmap="inferno",
        vmin=0, vmax=I.max()
    )
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title("(a) Patron completo de la camara")
    fig.colorbar(im, ax=ax, label="Intensidad [u.a.]", fraction=0.046)

    # ---- Panel (b): zoom central ----
    ax = axes[0, 1]
    zf   = cfg.zoom_frac
    N    = cfg.N_pix
    i0   = int(N * (0.5 - zf / 2))
    i1   = int(N * (0.5 + zf / 2))
    I_z  = I[i0:i1, i0:i1]
    ext_z = [
        x_mm[i0], x_mm[i1 - 1],
        y_mm[i0], y_mm[i1 - 1]
    ]
    ax.imshow(I_z, extent=ext_z, origin="lower", cmap="inferno",
              vmin=0, vmax=I.max())
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title(f"(b) Zoom central ({int(zf*100)}% del sensor)")
    rect_c = plt.Rectangle(
        (ext_z[0], ext_z[2]), ext_z[1]-ext_z[0], ext_z[3]-ext_z[2],
        linewidth=1.5, edgecolor="cyan", facecolor="none"
    )
    axes[0, 0].add_patch(rect_c)

    # ---- Panel (c): perfil perpendicular ----
    ax = axes[1, 0]
    D_um = Delta_perf * 1e6    # m -> um
    ax.plot(D_um, I_perf, color="steelblue", lw=0.8)
    ax.set_xlabel("Diferencia de camino optico Delta [um]")
    ax.set_ylabel("Intensidad [u.a.]")
    ax.set_title("(c) Perfil perpendicular a las franjas")
    ax.grid(True, alpha=0.3)

    # ---- Panel (d): contraste ----
    ax = axes[1, 1]
    D_cent_um = D_cent * 1e6

    if cfg.fuente == "amplio":
        # Curva teorica
        D_fit = np.linspace(D_cent_um.min(), D_cent_um.max(), 500)
        gamma_teo = np.exp(-(D_fit * 1e-6 / lc_teo) ** 2)
        ax.plot(D_fit, gamma_teo, "r-", lw=2,
                label=f"Teoria: lc = {lc_teo*1e6:.2f} um")

        # Puntos medidos
        ax.scatter(D_cent_um, V_ven, c="steelblue", s=30, zorder=5,
                   label="Contraste medido")

        # Ajuste
        if not np.isnan(lc_med):
            gamma_fit = np.exp(-(D_fit * 1e-6 / lc_med) ** 2)
            ax.plot(D_fit, gamma_fit, "g--", lw=2,
                    label=f"Ajuste:  lc = {lc_med*1e6:.2f} um")

        ax.set_ylim(-0.05, 1.15)
        ax.legend(fontsize=9)
    else:
        ax.axhline(1.0, color="r", lw=2, label="Fuente monocromatica: V = 1")
        ax.scatter(D_cent_um, V_ven, c="steelblue", s=30, zorder=5,
                   label="Contraste (esperado = 1)")
        ax.set_ylim(-0.05, 1.15)
        ax.legend(fontsize=9)

    ax.set_xlabel("Delta [um]")
    ax.set_ylabel("Visibilidad / Contraste")
    ax.set_title("(d) Envolvente de coherencia")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg.fig_nombre)
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    print(f"Figura guardada en: {ruta}")
    return lc_teo, lc_med


# ===========================================================================
# REPORTE EN CONSOLA
# ===========================================================================

def imprimir_reporte(cfg, lc_teo, lc_med):
    """Imprime un resumen de los parametros y resultados en consola."""
    sep = "=" * 60
    print(sep)
    print("  REPORTE - Simulador Interferometro de Michelson")
    print(sep)
    print(f"  Tipo de fuente       : {cfg.fuente}")
    print(f"  Longitud de onda     : {cfg.lambda_bar*1e9:.2f} nm")
    if cfg.fuente == "amplio":
        print(f"  FWHM espectral       : {cfg.delta_lambda*1e9:.2f} nm")
    print(f"  Inclinacion cenital  : {cfg.alpha_x*1e3:.2f} mrad")
    print(f"  Inclinacion azimutal : {cfg.alpha_y*1e3:.3f} mrad")
    print(f"  Desbalance medio d0  : {cfg.d0*1e6:.2f} um")
    print(f"  Tamano sensor        : {cfg.L_sensor*1e3:.1f} mm")
    print(f"  Pixeles              : {cfg.N_pix} x {cfg.N_pix}")
    print(sep)
    if cfg.fuente == "amplio":
        print(f"  lc teorico           : {lc_teo*1e6:.2f} um")
        if not np.isnan(lc_med) and not np.isinf(lc_med):
            err_rel = abs(lc_med - lc_teo) / lc_teo * 100.0
            print(f"  lc medido (ajuste)   : {lc_med*1e6:.2f} um")
            print(f"  Error relativo       : {err_rel:.1f}%")
            if err_rel < 10.0:
                print("  [OK] Validacion superada (error < 10%)")
            else:
                print("  [ADVERTENCIA] Error > 10%, revisar configuracion")
        else:
            print("  lc medido            : ajuste fallido")
    else:
        print("  Fuente monocromatica: lc -> infinito")
        print("  Contraste esperado   : V = 1 en todo el patron")
    print(sep)


# ===========================================================================
# PUNTO DE ENTRADA
# ===========================================================================

if __name__ == "__main__":
    cfg = Config()

    # Permite cambiar a monocromatico por argumento de linea de comandos
    if len(sys.argv) > 1 and sys.argv[1] == "mono":
        cfg.fuente     = "mono"
        cfg.fig_nombre = "michelson_patron_mono.png"

    lc_teo, lc_med = generar_figura(cfg)
    imprimir_reporte(cfg, lc_teo, lc_med)
