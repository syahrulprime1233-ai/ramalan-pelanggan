import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

torch.manual_seed(42)

# 1. Data: 1,797 gambar, setiap satu 64 piksel
data = load_digits()
X = data.data / 16.0      # skala piksel 0-16 jadi 0-1
y = data.target           # jawapan: nombor 0 hingga 9

# 2. Pecah data
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Tukar kepada tensor
X_latih_t = torch.tensor(X_latih, dtype=torch.float32)
X_uji_t = torch.tensor(X_uji, dtype=torch.float32)
y_latih_t = torch.tensor(y_latih, dtype=torch.long)

# 4. Neural network: 64 piksel -> 32 neuron -> 10 pilihan (0 hingga 9)
model = nn.Sequential(
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 10),
)

# 5. Alat belajar
kehilangan = nn.CrossEntropyLoss()
pengoptimum = torch.optim.Adam(model.parameters(), lr=0.01)

# 6. Latih 200 pusingan
for pusingan in range(200):
    ramalan = model(X_latih_t)
    loss = kehilangan(ramalan, y_latih_t)

    pengoptimum.zero_grad()
    loss.backward()
    pengoptimum.step()

    if (pusingan + 1) % 50 == 0:
        with torch.no_grad():
            tl = model(X_latih_t).argmax(dim=1).numpy()
            tu = model(X_uji_t).argmax(dim=1).numpy()
        print(f"Pusingan {pusingan + 1}: loss {loss.item():.3f} | latihan {accuracy_score(y_latih, tl):.2f} | ujian {accuracy_score(y_uji, tu):.2f}")

# 7. Tengok 10 tekaan
with torch.no_grad():
    teka = model(X_uji_t).argmax(dim=1).numpy()
print("Jawapan sebenar:", y_uji[:10])
print("Tekaan AI      :", teka[:10])


import matplotlib.pyplot as plt

# 8. Cari gambar yang AI silap
with torch.no_grad():
    teka = model(X_uji_t).argmax(dim=1).numpy()

salah = (teka != y_uji).nonzero()[0]
print("Jumlah silap:", len(salah), "daripada", len(y_uji))

plt.figure(figsize=(10, 4))
for i, idx in enumerate(salah[:10]):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_uji[idx].reshape(8, 8), cmap="gray_r")
    plt.title(f"Betul {y_uji[idx]}, AI {teka[idx]}")
    plt.axis("off")
plt.tight_layout()
plt.show()