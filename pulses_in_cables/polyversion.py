import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial.polynomial import Polynomial

# --- Data ---
data = {
    'cable': (
        ["15.09m ± 0.02m"] * 5 +
        ["30.5m ± 0.02m"] * 5 +
        ["48.36m ± 0.02m"] * 5 +
        ["75.84m ± 0.02m"] * 5
    ),
    'resistance': [10, 27, 51, 100, 270] * 4,
    'attenuation': [
        13.97940009, 5.31115355, 0.4572576592, -1.98262946, -3.867922345,
        14.57866455, 6.390268027, 1.1917138, -1.242958135, -3.592156656,
        14.35547136, 6.303092767, 1.534132538, -1.15983894, -2.893655896,
        15.2929756, 7.400995878, 2.722218298, 0, -2.229840258
    ]
}
df = pd.DataFrame(data)

degree = 4   # change to 2 for quadratic

plt.figure(figsize=(9, 7))

for cable, group in df.groupby('cable'):
    x, y = group['resistance'].to_numpy(), group['attenuation'].to_numpy()

    coeffs = np.polyfit(x, y, degree)
    poly = np.poly1d(coeffs)

    x_fit = np.linspace(min(x), max(x), 200)
    y_fit = poly(x_fit)

    residuals = y - poly(x)
    chi2 = np.sum(residuals ** 2)
    chi2_red = chi2 / (len(x) - (degree + 1))

    print(f"\n{cable} — Polynomial degree {degree}")
    print(f"Coefficients: {coeffs}")
    print(f"Chi² = {chi2:.4f},  Reduced χ² = {chi2_red:.4f}")

    plt.scatter(x, y, label=f'{cable} data')
    plt.plot(x_fit, y_fit, label=f'{cable} poly fit')

plt.title(f'Polynomial Fit (degree {degree}): Attenuation vs Resistance', fontsize=18)
plt.xlabel('Resistance (Ω)', fontsize=16)
plt.ylabel('Attenuation [dB]', fontsize=16)
plt.legend(fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.show()