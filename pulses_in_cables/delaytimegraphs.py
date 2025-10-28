import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Create the DataFrame manually from your table
data = {
    'Number of LC units': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
    'Delay time (microsecs)': [
        4,
        8,
        13,
        17,
        21,
        25,
        29,
        33,
        36,
        40,
        43,
        47,
        51,
        55,
        59,
        63,
        63,
        66,
        70,
        74,
        78,
        81,
        85,
        89,
        92,
        96,
        100,
        103,
        107,
        111,
        115,
        118,
        132,
        139,
        161,
        165,
        154,
        156,
        159,
        158,
        159]
    }

df = pd.DataFrame(data)

# --- define the fit model (you can change to np.log(x) or np.exp(x) later) ---
def linear(x, a, b):
    return a * x + b

# --- plot setup ---
plt.figure(figsize=(9, 7))

x = df['Number of LC units'].to_numpy()
y = df['Delay time (microsecs)'].to_numpy()

    # Fit curve (linear model)
popt, pcov = curve_fit(linear, x, y)
a, b = popt

    # Predicted (fit) values
y_fit = linear(x, a, b)
residuals = y - y_fit

    # Chi-squared (assuming equal uncertainties)
chi2 = np.sum((residuals) ** 2)
chi2_reduced = chi2 / (len(x) - 2)

print(f"  Best-fit line: y = {a:.4f}x + {b:.4f}")
print(f"  Chi-squared: {chi2:.4f}")
print(f"  Reduced chi-squared: {chi2_reduced:.4f}")

    # Generate smooth curve for plot
x_smooth = np.linspace(min(x), max(x), 200)
y_smooth = linear(x_smooth, a, b)

    # Plot raw data and best-fit line
plt.scatter(x, y)
plt.plot(x_smooth, y_smooth)

plt.title('Delay time increases linearly with respect to the number of LC units', fontsize=18)
plt.xlabel('Number of LC units', fontsize=16)
plt.ylabel('Delay time (microsecs)', fontsize=16)
plt.grid(True)
plt.tight_layout()
plt.show()


# y_fit = linear(x, *popt)
# residuals = y - y_fit

# plt.title("Residuals plot for Delay Time vs Number of LC Units", fontsize=18)
# plt.scatter(x, residuals, color='black')
# plt.axhline(0, color='red', linestyle='--')
# plt.xlabel('Number of LC units', fontsize=16)
# plt.ylabel('Residuals (microsecs)', fontsize=16)
# plt.grid(True)

# plt.tight_layout()
# plt.show()