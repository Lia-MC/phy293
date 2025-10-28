import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# --- Data ---
cable_length = np.array([48.36, 15.09, 30.5, 75.84])  # in meters
delay = np.array([235.7, 80.0, 155.7, 385.7])        # in nanoseconds

# --- Linear model ---
def linear(x, a, b):
    return a * x + b

# --- Fit ---
popt, pcov = curve_fit(linear, cable_length, delay)
a, b = popt

# --- Predicted values and residuals ---
y_fit = linear(cable_length, a, b)
residuals = delay - y_fit

# --- Chi-squared ---
chi2 = np.sum(residuals ** 2)
chi2_reduced = chi2 / (len(cable_length) - 2)

print(f"Best-fit line: y = {a:.4f} * x + {b:.4f}")
print(f"Chi-squared: {chi2:.4f}")
print(f"Reduced chi-squared: {chi2_reduced:.4f}")

# --- Plot ---
plt.figure(figsize=(8,6))
x_smooth = np.linspace(min(cable_length), max(cable_length), 200)
y_smooth = linear(x_smooth, a, b)

# plt.scatter(cable_length, delay, color='blue', label='Data')
# plt.plot(x_smooth, y_smooth, color='red', label='Linear fit')
# plt.xlabel('Cable length (m)', fontsize=16)
# plt.ylabel('Delay (ns)', fontsize=16)
# plt.title('Delay vs Cable Length (Linear Fit)', fontsize=18)
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
# plt.show()

# --- Residuals plot ---
plt.figure(figsize=(8,5))
plt.scatter(cable_length, residuals, color='black')
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Cable length (m)', fontsize=16)
plt.ylabel('Residuals (ns)', fontsize=16)
plt.title('Residuals of Linear Fit', fontsize=18)
plt.grid(True)
plt.tight_layout()
plt.show()
