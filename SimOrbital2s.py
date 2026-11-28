# Proyecto - Simulacion del orbital 2s del atomo de Hidrogeno
# Fase Clasica: pide x puntos, llama Radius y Orbpos desde Q#, grafica la nube 2s.

import math
import random
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import qsharp

this_dir = Path(__file__).parent
qsharp.init(project_root=str(this_dir))

from qsharp.code import HydrogenOrbital  # pyright: ignore[reportMissingImports]


PROB_RADIUS = [
    0.000, 0.050, 0.000, 0.065, 0.150, 0.200, 0.180, 0.144,
    0.104, 0.064, 0.030, 0.007, 0.003, 0.002, 0.001, 0.000,
]


# Valores criticos de chi-cuadrado al 5% de significancia.
CHI2_CRIT_RADIUS = 21.026   # 12 grados de libertad (13 radios con p > 0)
CHI2_CRIT_ORBPOS = 49.802   # 35 grados de libertad (36 bines de 10 grados)
BLOQUE = 500                # llamadas a Q# por lote


def pedir_cantidad_puntos():
    while True:
        try:
            x = int(input("Cantidad de puntos a graficar (minimo 100, maximo 50000): "))
        except ValueError:
            print("  Debe ingresar un numero entero.")
            continue
        if 100 <= x <= 50000:
            return x
        print("  El valor debe estar entre 100 y 50000.")


def verificar_radius(shots):
    print(f"\nVerificacion de probabilidades de Radius ({shots} shots):")
    print(f"  {'r':>3} | {'esperado':>8} | {'obtenido':>8}")
    vals = []
    while len(vals) < shots:
        vals.extend(HydrogenOrbital.RadiusBatch(min(BLOQUE, shots - len(vals))))
    counts = np.bincount(vals, minlength=16)
    for r in range(16):
        print(f"  {r:3d} | {PROB_RADIUS[r]:8.4f} | {counts[r] / shots:8.4f}")
    p = np.array(PROB_RADIUS)
    mask = p > 0
    imposibles = int(counts[~mask].sum())
    chi2 = float((((counts[mask] - shots * p[mask]) ** 2) / (shots * p[mask])).sum())
    ok = imposibles == 0 and chi2 <= CHI2_CRIT_RADIUS
    print(f"  resultados con probabilidad 0 observados: {imposibles}")
    print(f"  chi2 = {chi2:.2f} (limite 5%: {CHI2_CRIT_RADIUS}) -> {'CUMPLE' if ok else 'NO CUMPLE'}")


def verificar_orbpos(shots):
    print(f"\nVerificacion de uniformidad de Orbpos ({shots} shots):")
    vals = []
    while len(vals) < shots:
        vals.extend(HydrogenOrbital.OrbposBatch(min(BLOQUE, shots - len(vals))))
    vals = np.array(vals)
    fuera = int(((vals < 0) | (vals > 359)).sum())
    print(f"  rango: {vals.min()}..{vals.max()}, fuera de 0..359: {fuera}")
    print(f"  promedio: {vals.mean():.2f} (esperado ~179.5)")
    bines = np.bincount(vals // 10, minlength=36)[:36]
    esperado = shots / 36
    print(f"  por bin de 10 grados (esperado ~{esperado:.0f}):")
    for b in range(36):
        print(f"    {b*10:3d}-{b*10+9:3d}: {bines[b]}")
    chi2 = float((((bines - esperado) ** 2) / esperado).sum())
    ok = fuera == 0 and chi2 <= CHI2_CRIT_ORBPOS
    print(f"  chi2 = {chi2:.2f} (limite 5%: {CHI2_CRIT_ORBPOS}) -> {'CUMPLE' if ok else 'NO CUMPLE'}")


def generar_puntos(x):
    print(f"\nGenerando {x} puntos cuanticos...")
    xs, ys = [], []
    while len(xs) < x:
        tam = min(BLOQUE, x - len(xs))
        for r, theta in HydrogenOrbital.Points(tam):
            # Pequeno jitter radial para que la nube no se vea anillada
            # (r es discreto, pero cada radio representa una franja fisica).
            r_cont = r + random.uniform(-0.5, 0.5)
            rad = math.radians(theta)
            xs.append(r_cont * math.cos(rad))
            ys.append(r_cont * math.sin(rad))
        print(f"  {len(xs)}/{x}")
    return xs, ys


def graficar(xs, ys, x):
    fig, ax = plt.subplots(figsize=(8, 8), facecolor="black")
    ax.set_facecolor("black")
    ax.scatter(xs, ys, s=4, c="cyan", alpha=0.35, edgecolors="none")
    ax.set_aspect("equal")
    ax.set_xlim(-16, 16)
    ax.set_ylim(-16, 16)
    ax.set_title(
        f"Orbital 2s del atomo de Hidrogeno  ({x} puntos)",
        color="white",
    )
    ax.set_xlabel("x (radios de Bohr)", color="white")
    ax.set_ylabel("y (radios de Bohr)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("white")

    salida = this_dir / "orbital2s.png"
    fig.savefig(salida, dpi=120, facecolor="black")
    print(f"\nGrafico guardado en: {salida}")
    plt.show()


def main():
    x = pedir_cantidad_puntos()

    # Verificacion de probabilidades (satisface el "se debe poder demostrar"
    # de ambas operaciones). Shots fijos para que no dependa de x.
    verificar_radius(10000)
    verificar_orbpos(36000)

    xs, ys = generar_puntos(x)
    graficar(xs, ys, x)


if __name__ == "__main__":
    main()
