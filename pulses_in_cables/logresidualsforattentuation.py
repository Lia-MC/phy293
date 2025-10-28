import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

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

# --- Model definition ---
def log_model(x, a, b):
    return a * np.log(x) + b

# --- Fit and store results ---
fit_results = {}
for cable, group in df.groupby('cable'):
    x, y = group['resistance'].to_numpy(), group['attenuation'].to_numpy()
    popt, _ = curve_fit(log_model, x, y, p0=[15, 0])  # <-- 2 parameters only
    fit_results[cable] = (x, y, popt)

# --- Generate residual plots for all cables in one figure ---
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.flatten()

for ax, (cable, (x, y, popt)) in zip(axes, fit_results.items()):
    y_fit = log_model(x, *popt)
    residuals = y - y_fit

    ax.scatter(x, residuals, color='black')
    ax.axhline(0, color='red', linestyle='--')
    ax.set_title(f'Residuals: {cable}', fontsize=18)
    ax.set_xlabel('Resistance (Ω)', fontsize=16)
    ax.set_ylabel('Residual (dB)', fontsize=16)
    ax.grid(True)

plt.tight_layout()
plt.show()