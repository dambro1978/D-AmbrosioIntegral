import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CERCHIO PASSANTE PER 3 PUNTI
# ============================================================

def circumcircle(p1, p2, p3, eps=1e-12):
    """
    Restituisce:
        centro (cx, cy)
        raggio r
        angolo orientato theta
        area settore
        lunghezza arco
    """

    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3

    # Determinante
    D = 2 * (
        x1 * (y2 - y3)
        + x2 * (y3 - y1)
        + x3 * (y1 - y2)
    )

    # Caso quasi collineare
    if abs(D) < eps:
        return None

    U = (
        (x1**2 + y1**2) * (y2 - y3)
        + (x2**2 + y2**2) * (y3 - y1)
        + (x3**2 + y3**2) * (y1 - y2)
    )

    V = (
        (x1**2 + y1**2) * (x3 - x2)
        + (x2**2 + y2**2) * (x1 - x3)
        + (x3**2 + y3**2) * (x2 - x1)
    )

    cx = U / D
    cy = V / D

    # Raggio
    r = np.sqrt((x1 - cx)**2 + (y1 - cy)**2)

    # Vettori dal centro
    a = np.array([x1 - cx, y1 - cy])
    b = np.array([x3 - cx, y3 - cy])

    # Angolo orientato
    det = a[0]*b[1] - a[1]*b[0]
    dot = np.dot(a, b)

    theta = np.arctan2(det, dot)

    # Area settore
    sector_area = 0.5 * r**2 * theta

    # Lunghezza arco
    arc_length = r * abs(theta)

    return {
        "center": (cx, cy),
        "radius": r,
        "theta": theta,
        "sector_area": sector_area,
        "arc_length": arc_length
    }


# ============================================================
# INTEGRALE DI D'AMBROSIO
# ============================================================

def dambrosio_integral(f, a, b, n=200):
    """
    Calcola:
        - somma delle aree dei settori
        - somma delle lunghezze d'arco
    """

    xs = np.linspace(a, b, n)
    ys = f(xs)

    total_area = 0.0
    total_length = 0.0

    arcs = []

    for i in range(1, n - 1):

        p1 = (xs[i - 1], ys[i - 1])
        p2 = (xs[i], ys[i])
        p3 = (xs[i + 1], ys[i + 1])

        circle = circumcircle(p1, p2, p3)

        if circle is None:
            continue

        total_area += circle["sector_area"]
        total_length += circle["arc_length"]

        arcs.append(circle)

    return {
        "area": total_area,
        "length": total_length,
        "x": xs,
        "y": ys,
        "arcs": arcs
    }


# ============================================================
# ESEMPIO
# ============================================================

def f(x):
    return -x**2


result = dambrosio_integral(f, -1, 1, n=300)

print("D'Ambrosio Area Approximation:")
print(result["area"])

print("\nD'Ambrosio Arc Length Approximation:")
print(result["length"])


# ============================================================
# PLOT
# ============================================================

x_plot = np.linspace(-1, 1, 1000)

plt.figure(figsize=(10, 6))
plt.plot(x_plot, f(x_plot), linewidth=2)

# punti campionati
plt.scatter(result["x"], result["y"], s=10)

plt.title("D'Ambrosio Integral - Arc Approximation")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(True)

plt.show()
