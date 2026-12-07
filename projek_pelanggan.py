import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Baca dan bersihkan data
df = pd.read_csv("pelanggan.csv")
df["bil_bulanan"] = df["bil_bulanan"].str.replace("RM", "").str.strip()
df["bil_bulanan"] = pd.to_numeric(df["bil_bulanan"])
df = df.dropna(subset=["umur", "tempoh_bulan", "bil_aduan"])
print("Baris tinggal:", df.shape[0])

# 2. Input (X) dan sasaran (y)
X = df[["umur", "tempoh_bulan", "bil_bulanan", "bil_aduan"]]
y = df["berhenti"]

# 3. Semak: berapa peratus pelanggan berhenti?
print("Peratus berhenti:", round(y.mean() * 100, 1), "%")
print("Accuracy kalau teka 'kekal' semua:", round((1 - y.mean()) * 100, 1), "%")

# 4. Pecah data
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Tiga model
senarai = {
    "Logistic": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
}

# 6. Latih dan bandingkan
for nama, ai in senarai.items():
    ai.fit(X_latih, y_latih)
    markah_latih = accuracy_score(y_latih, ai.predict(X_latih))
    markah_uji = accuracy_score(y_uji, ai.predict(X_uji))
    print(f"{nama}: latihan {markah_latih:.2f} | ujian {markah_uji:.2f}")

    # 7. Cross-validation: uji 5 kali
from sklearn.model_selection import cross_val_score
print("--- Cross-validation (5 kali) ---")
for nama, ai in senarai.items():
    skor = cross_val_score(ai, X, y, cv=5)
    print(f"{nama}: {skor.round(2)} | purata {skor.mean():.2f}")