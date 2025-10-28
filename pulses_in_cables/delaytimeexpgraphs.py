import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# --- Create the DataFrame ---
data = {
    'Number of LC units': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
    'Delay time (microsecs)': [
        4, 8, 13, 17, 21, 25, 29, 33, 36, 40, 43, 47, 51, 55, 59, 63, 63, 66, 70, 74,
        78, 81, 85, 89, 92, 96, 100, 103, 107, 111, 115, 118, 132, 139, 161, 165, 154, 156, 159, 158, 159]
}

df = pd.DataFrame(data)

# --- Exponential fit model ---
def exp_model(x, a, b, c):
    return a * np.exp(b * x) + c

# --- Prepare data ---
x = df['Number of LC units'].to_numpy()
y = df['Delay time (microsecs)'].to_numpy()

# --- Fit the exponential curve ---
popt, pcov = curve_fit(exp_model, x, y, p0=(1, 0.01, 1))  # initial guess
a, b, c = popt

# --- Predicted values & residuals ---
y_fit = exp_model(x, a, b, c)
residuals = y - y_fit

# --- Chi-squared ---
chi2 = np.sum(residuals ** 2)
chi2_reduced = chi2 / (len(x) - 3)  # 3 parameters in exp model

print(f"Best-fit exponential: y = {a:.4f} * exp({b:.4f} * x) + {c:.4f}")
print(f"Chi-squared: {chi2:.4f}")
print(f"Reduced chi-squared: {chi2_reduced:.4f}")

# --- Plot fit ---
plt.figure(figsize=(9, 7))
x_smooth = np.linspace(min(x), max(x), 200)
y_smooth = exp_model(x_smooth, a, b, c)

plt.scatter(x, y, label='Data')
plt.plot(x_smooth, y_smooth, color='red', label='Exponential fit')
plt.title('Delay time vs Number of LC units (Exponential Fit)', fontsize=18)
plt.xlabel('Number of LC units', fontsize=16)
plt.ylabel('Delay time (microsecs)', fontsize=16)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# --- Plot residuals ---
plt.figure(figsize=(9, 5))
plt.scatter(x, residuals, color='black')
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Number of LC units', fontsize=16)
plt.ylabel('Residuals (microsecs)', fontsize=16)
plt.grid(True)
plt.title('Residuals of Exponential Fit', fontsize=16)
plt.tight_layout()
plt.show()