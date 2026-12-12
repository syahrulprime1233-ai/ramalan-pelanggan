import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Baca data
df = pd.read_csv("ulasan.csv")
print("Bilangan ulasan:", df.shape[0])
print(df["sentimen"].value_counts())

# 2. Teks (X) dan sasaran (y)
X_teks = df["ulasan"]
y = df["sentimen"]

# 3. Pecah data
X_latih_teks, X_uji_teks, y_latih, y_uji = train_test_split(
    X_teks, y, test_size=0.2, random_state=42
)

# 4. Tukar teks jadi nombor
pengira = CountVectorizer()
X_latih = pengira.fit_transform(X_latih_teks)
X_uji = pengira.transform(X_uji_teks)

# 5. Latih
ai = LogisticRegression(max_iter=1000)
ai.fit(X_latih, y_latih)

# 6. Ukur
print("Latihan:", round(accuracy_score(y_latih, ai.predict(X_latih)), 2))
print("Ujian:", round(accuracy_score(y_uji, ai.predict(X_uji)), 2))
print("Teka membuta (kelas terbanyak):", round(y_uji.value_counts(normalize=True).max(), 2))

# 7. Cuba ulasan baru
baru = ["Makanan sedap dan staf ramah", "Servis lambat dan tempat kotor"]
print(ai.predict(pengira.transform(baru)))

# 8. Perkataan paling penting
perkataan = pengira.get_feature_names_out()
skor = pd.Series(ai.coef_[0], index=perkataan).sort_values()

print("Paling NEGATIF:")
print(skor.head(5).round(2))
print("Paling POSITIF:")
print(skor.tail(5).round(2))

# 9. Ayat bercampur
bercampur = ["Makanan sedap tapi servis lambat", "Servis lambat tapi makanan sedap"]
print(ai.predict(pengira.transform(bercampur)))
