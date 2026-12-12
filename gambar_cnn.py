import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

torch.manual_seed(42)

# 1. Data: kekalkan bentuk gambar 8x8 (jangan ratakan)
data = load_digits()
X = data.images / 16.0     # bentuk (1797, 8, 8), skala 0-1
y = data.target

# 2. Pecah data
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Tensor: tambah 1 saluran warna -> (bilangan, 1, 8, 8)
X_latih_t = torch.tensor(X_latih, dtype=torch.float32).unsqueeze(1)
X_uji_t = torch.tensor(X_uji, dtype=torch.float32).unsqueeze(1)
y_latih_t = torch.tensor(y_latih, dtype=torch.long)

# 4. CNN
model = nn.Sequential(
    nn.Conv2d(1, 8, kernel_size=3, padding=1),    # cari 8 jenis bentuk
    nn.ReLU(),
    nn.MaxPool2d(2),                              # kecilkan 8x8 -> 4x4
    nn.Conv2d(8, 16, kernel_size=3, padding=1),   # cari 16 bentuk lebih rumit
    nn.ReLU(),
    nn.MaxPool2d(2),                              # kecilkan 4x4 -> 2x2
    nn.Flatten(),                                 # 16 x 2 x 2 = 64 nombor
    nn.Linear(64, 10),                            # 10 pilihan (0 hingga 9)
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

# 7. Berapa yang silap?
with torch.no_grad():
    teka = model(X_uji_t).argmax(dim=1).numpy()
print("Jumlah silap:", (teka != y_uji).sum(), "daripada", len(y_uji))