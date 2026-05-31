import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Carga semanal de ejemplo (lunes a domingo)
train_data = pd.DataFrame(
    {
        "dia": [
            "Lunes",
            "Martes",
            "Miércoles",
            "Jueves",
            "Viernes",
            "Sábado",
            "Domingo",
        ],
        "carga": [45, 60, 30, 75, 50, 90, 20],
    }
)

cargas = train_data["carga"]
carga_semanal = cargas.sum()
media_diaria = cargas.mean()
desviacion = cargas.std(ddof=0)

# Monotonía y strain de Foster (1998)
monotonia = media_diaria / desviacion if desviacion > 0 else np.nan
strain = carga_semanal * monotonia

print(train_data.to_string(index=False))
print(f"\nCarga semanal total: {carga_semanal:.0f}")
print(f"Monotonía (Foster):  {monotonia:.2f}")
print(f"Strain (Foster):     {strain:.0f}")

# Gráfico de barras
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(train_data["dia"], train_data["carga"], color="steelblue", edgecolor="white")
ax.set_title("Carga de entrenamiento semanal")
ax.set_xlabel("Día")
ax.set_ylabel("Carga")
ax.set_axisbelow(True)
ax.yaxis.grid(True, linestyle="--", alpha=0.7)
ax.bar_label(bars, fmt="%.0f", padding=3)
plt.tight_layout()
plt.show()
