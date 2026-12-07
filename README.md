# Ramalan Pelanggan Berhenti Langgan

Projek machine learning untuk meramal sama ada pelanggan akan berhenti langgan.

## Masalah
Syarikat mahu tahu pelanggan mana berisiko berhenti, supaya boleh ambil tindakan lebih awal.

## Data
- `pelanggan.csv`: 1,000 pelanggan (**data rekaan untuk latihan**)
- Kolum: umur, tempoh langganan (bulan), bil bulanan, bilangan aduan, berhenti (0/1)
- Data kotor: teks "RM" dalam bil, dan nilai kosong

## Kaedah
1. Bersihkan data (buang "RM", buang baris kosong): 886 baris tinggal
2. Pecah 80% latihan, 20% ujian
3. Bandingkan 3 model: Logistic Regression, Decision Tree, Random Forest
4. Nilai dengan accuracy dan cross-validation (5 kali)

## Keputusan
| Model | Latihan | Ujian | Purata CV |
|---|---|---|---|
| Logistic Regression | 0.84 | 0.90 | 0.86 |
| Decision Tree | 1.00 | 0.78 | 0.79 |
| Random Forest | 1.00 | 0.87 | 0.84 |

## Pemerhatian
- Hanya 16.9% pelanggan berhenti. Meneka "kekal" untuk semua sudah dapat 83.1%, jadi accuracy tinggi sahaja tidak cukup.
- Decision Tree **overfitting**: latihan 1.00 tetapi ujian hanya 0.78.
- Logistic Regression paling stabil pada data ini.

## Cara jalankan
    pip install pandas scikit-learn
    python projek_pelanggan.py