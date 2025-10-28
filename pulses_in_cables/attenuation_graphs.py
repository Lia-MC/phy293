import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Create the DataFrame manually from your table
data = {
    'cable': ["15.09m ± 0.02m","15.09m ± 0.02m","15.09m ± 0.02m","15.09m ± 0.02m","15.09m ± 0.02m", "30.5m ± 0.02m","30.5m ± 0.02m","30.5m ± 0.02m","30.5m ± 0.02m","30.5m ± 0.02m", "48.36m ± 0.02m","48.36m ± 0.02m","48.36m ± 0.02m","48.36m ± 0.02m","48.36m ± 0.02m","75.84m ± 0.02m","75.84m ± 0.02m","75.84m ± 0.02m","75.84m ± 0.02m","75.84m ± 0.02m"],
    'resistance': [10,27,51,100,270]*4,
    'attenuation': [
        13.97940009, 5.31115355, 0.4572576592, -1.98262946, -3.867922345,
        14.57866455, 6.390268027, 1.1917138, -1.242958135, -3.592156656,
        14.35547136, 6.303092767, 1.534132538, -1.15983894, -2.893655896,
        15.2929756, 7.400995878, 2.722218298, 0, -2.229840258
    ]
}

df = pd.DataFrame(data)

# --- define the fit model (you can change to np.log(x) or np.exp(x) later) ---
def linear(x, a, b):
    return a * x + b

# --- plot setup ---
plt.figure(figsize=(9, 7))

# --- loop through each cable group ---
for cable, group in df.groupby('cable'):
    x = group['resistance'].to_numpy()
    y = group['attenuation'].to_numpy()

    # Fit curve (linear model)
    popt, pcov = curve_fit(linear, x, y)
    a, b = popt

    # Predicted (fit) values
    y_fit = linear(x, a, b)
    residuals = y - y_fit

    # Chi-squared (assuming equal uncertainties)
    chi2 = np.sum((residuals) ** 2)
    chi2_reduced = chi2 / (len(x) - 2)

    print(f"\nCable: {cable}")
    print(f"  Best-fit line: y = {a:.4f}x + {b:.4f}")
    print(f"  Chi-squared: {chi2:.4f}")
    print(f"  Reduced chi-squared: {chi2_reduced:.4f}")

    # Generate smooth curve for plot
    x_smooth = np.linspace(min(x), max(x), 200)
    y_smooth = linear(x_smooth, a, b)

    # Plot raw data and best-fit line
    plt.scatter(x, y, label=f'{cable} data')
    plt.plot(x_smooth, y_smooth, label=f'{cable} fit')

plt.title('Attenuation vs Resistance (with Best-Fit Lines)', fontsize=18)
plt.xlabel('Resistance (Ω)', fontsize=16)
plt.ylabel('Attenuation [dB]', fontsize=16)
plt.legend(title='Cable', fontsize=12, title_fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.show()