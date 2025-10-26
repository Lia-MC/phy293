import pandas as pd
import matplotlib.pyplot as plt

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

# Plot
plt.figure(figsize=(8,6))
for cable, group in df.groupby('cable'):
    plt.plot(group['resistance'], group['attenuation'], marker='o', label=f'Cable {cable}')

plt.title('Attenuation vs Resistance for Each Cable', fontsize=18)
plt.xlabel('Resistance (Ω)', fontsize=16)
plt.ylabel('Attenuation [dB]', fontsize=16)
plt.legend(title='Cable', fontsize=14, title_fontsize=16)
plt.grid(True)
plt.tight_layout()
plt.show()