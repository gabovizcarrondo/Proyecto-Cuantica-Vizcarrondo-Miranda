# Proyecto - Simulacion del orbital 2s del atomo de Hidrogeno
# Fase Clasica: pide x puntos, llama Radius y Orbpos desde Q#, grafica la nube 2s.
# GabrielVizcarrondo

import math
import random
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import qsharp

this_dir = Path(__file__).parent
qsharp.init(project_root=str(this_dir))

from qsharp.code import HydrogenOrbital  # pyright: ignore[reportMissingImports]


PROB_RADIUS = [
    0.000, 0.050, 0.000, 0.065, 0.150, 0.200, 0.180, 0.144,
    0.104, 0.064, 0.030, 0.007, 0.003, 0.002, 0.001, 0.000,
]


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
    c = Counter(HydrogenOrbital.Radius() for _ in range(shots))
    for r in range(16):
        obs = c.get(r, 0) / shots
        print(f"  {r:3d} | {PROB_RADIUS[r]:8.4f} | {obs:8.4f}")


def verificar_orbpos(shots):
    print(f"\nVerificacion de uniformidad de Orbpos ({shots} shots):")
    vals = [HydrogenOrbital.Orbpos() for _ in range(shots)]
    mn, mx = min(vals), max(vals)
    avg = sum(vals) / shots
    fuera = sum(1 for v in vals if v < 0 or v > 359)
    print(f"  rango: {mn}..{mx}, fuera de 0..359: {fuera}")
    print(f"  promedio: {avg:.2f} (esperado ~179.5)")
    dec = Counter(v // 36 for v in vals)  # 10 bins de 36 grados
    esperado = shots / 10
    print(f"  por bin de 36 grados (esperado ~{esperado:.0f}):")
    for b in range(10):
        print(f"    {b*36:3d}-{b*36+35:3d}: {dec.get(b, 0)}")


def generar_puntos(x):
    print(f"\nGenerando {x} puntos cuanticos...")
    xs, ys = [], []
    for i in range(x):
        r = HydrogenOrbital.Radius()
        theta = HydrogenOrbital.Orbpos()
        # Pequeno jitter radial para que la nube no se vea anillada
        # (r es discreto, pero cada radio representa una franja fisica).
        r_cont = r + random.uniform(-0.5, 0.5)
        rad = math.radians(theta)
        xs.append(r_cont * math.cos(rad))
        ys.append(r_cont * math.sin(rad))
        if (i + 1) % max(1, x // 10) == 0:
            print(f"  {i + 1}/{x}")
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
    verificar_radius(5000)
    verificar_orbpos(3600)

    xs, ys = generar_puntos(x)
    graficar(xs, ys, x)


if __name__ == "__main__":
    main()
