import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

torch.manual_seed(42)

# 1. Baca dan bersihkan (sama seperti sebelum ini)
df = pd.read_csv("pelanggan.csv")
df["bil_bulanan"] = pd.to_numeric(df["bil_bulanan"].str.replace("RM", "").str.strip())
df = df.dropna(subset=["umur", "tempoh_bulan", "bil_aduan"])

X = df[["umur", "tempoh_bulan", "bil_bulanan", "bil_aduan"]].values
y = df["berhenti"].values

# 2. Pecah dan samakan skala
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=0.2, random_state=42
)
skala = StandardScaler()
X_latih = skala.fit_transform(X_latih)
X_uji = skala.transform(X_uji)

# 3. Tukar kepada tensor
X_latih_t = torch.tensor(X_latih, dtype=torch.float32)
X_uji_t = torch.tensor(X_uji, dtype=torch.float32)
y_latih_t = torch.tensor(y_latih, dtype=torch.float32).reshape(-1, 1)

# 4. Bina neural network: 4 -> 16 -> 8 -> 1
model = nn.Sequential(
    nn.Linear(4, 16),
    nn.ReLU(),
    nn.Linear(16, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
)

# 5. Alat belajar
kehilangan = nn.BCEWithLogitsLoss()
pengoptimum = torch.optim.Adam(model.parameters(), lr=0.01)

# 6. Latih 1000 pusingan
for pusingan in range(1000):
    ramalan = model(X_latih_t)
    loss = kehilangan(ramalan, y_latih_t)

    pengoptimum.zero_grad()
    loss.backward()
    pengoptimum.step()

    if (pusingan + 1) % 200 == 0:
        with torch.no_grad():
            tl = (torch.sigmoid(model(X_latih_t)) > 0.5).int().flatten().numpy()
            tu = (torch.sigmoid(model(X_uji_t)) > 0.5).int().flatten().numpy()
        print(f"Pusingan {pusingan + 1}: loss {loss.item():.3f} | latihan {accuracy_score(y_latih, tl):.2f} | ujian {accuracy_score(y_uji, tu):.2f}")