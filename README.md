# ALM & IRRBB Engine — Asset-Liability Management & Interest Rate Risk in the Banking Book

Mesin analitik dan dashboard eksekutif **Asset-Liability Committee (ALCO)** untuk mengukur, mensimulasikan, dan memitigasi risiko suku bunga pada *Banking Book* (**IRRBB**) serta risiko likuiditas (**LCR**) berdasarkan standar **Basel III (BCBS d368)** dan **SEOJK 12/SEOJK.03/2018**, menggunakan data neraca riil **PT Bank Rakyat Indonesia (Persero) Tbk (Individual) per 31 Oktober 2026**.

---

## 1. Latar Belakang Bisnis

Bank komersial menjalankan fungsi *maturity transformation*—menghimpun dana pihak ketiga (DPK) berjangka pendek (CASA dan Deposito) untuk menyalurkan kredit dan membeli surat berharga (SBN) berjangka menengah hingga panjang. Ketidaksesuaian profil *repricing* antara aset dan liabilitas menimbulkan dua risiko utama:
1. **Risiko Nilai Ekonomis Ekuitas ($\Delta\text{EVE}$):** Perubahan nilai kini bersih (*Present Value*) seluruh arus kas *Banking Book* akibat pergeseran kurva suku bunga. OJK menetapkan batas *outlier* sebesar **maksimal 15% dari Modal Inti (Tier 1 Capital)**.
2. **Risiko Pendapatan Bunga Bersih ($\Delta\text{NII}$):** Fluktuasi pendapatan bunga bersih dalam horizon 12 bulan ke depan akibat instrumen yang mengalami *repricing* dalam $\le 1$ tahun serta elastisitas bunga DPK (*deposit pass-through beta*).
3. **Risiko Likuiditas (LCR):** Kemampuan cadangan aset likuid berkualitas tinggi (**HQLA Level 1**) menutupi arus kas keluar bersih 30 hari (*Net Cash Outflows*) pada kondisi tekanan pasar (batas minimum OJK: **100%**).

---

## 2. Referensi Data

| Sumber Data | File | Cakupan |
| :--- | :--- | :--- |
| **Laporan Keuangan BRI (Individual)** | `data/raw/BRI_Lapkeu_M10_2026_Eng.pdf` | Posisi neraca *Banking Book* per 31 Oktober 2026 (Rp Miliar), Modal Inti Tier 1 (`Rp 310,735.27 M`), Annualized NII (`Rp 114,126.79 M`), dan *Unused Loan Commitments* (`Rp 115,528.68 M`). |
| **Kurva Imbal Hasil SBN & BI-Rate** | `data/raw/yield_antar_tenor_bi_rate.csv` | Data harian imbal hasil SBN tenor `1Y`–`30Y` dan `BI_Rate` (digunakan untuk kalibrasi kurva NSS terkini per `2026-09-22`). |
| **FRED Indonesia 3M Interbank Rate** | `data/raw/IR3TIB01IDM156N.csv` | Suku bunga pasar uang 3 bulan bulanan (`2015-01` s.d. `2025-12`, 132 observasi bulanan) untuk regresi ekonometrika *Deposit Beta*. |

---

## 3. Metodologi Matematis

### A. Kalibrasi Kurva Yield Nelson-Siegel-Svensson (NSS) & 6 Skenario Shock Basel III
Kurva *zero-coupon* kontinu pada tenor $t$ (tahun) dimodelkan dengan NSS:

$$y(t) = \beta_0 + \beta_1 \left(\frac{1 - e^{-t/\lambda_1}}{t/\lambda_1}\right) + \beta_2 \left(\frac{1 - e^{-t/\lambda_1}}{t/\lambda_1} - e^{-t/\lambda_1}\right) + \beta_3 \left(\frac{1 - e^{-t/\lambda_2}}{t/\lambda_2} - e^{-t/\lambda_2}\right)$$

Kurva diproyeksikan ke **19 IRRBB time buckets** (`Overnight` s.d. `> 20Y`) dengan 6 skenario *shock* standar IDR (BCBS/SEOJK):
- **Parallel Up (+400 bps)** & **Parallel Down (-400 bps)**
- **Short Rate Up (+500 bps)** & **Short Rate Down (-500 bps)** dengan *decay factor* $S_{\text{short}}(t) = e^{-t/4}$
- **Steepener** ($-0.65 \Delta R_{\text{short}} + 0.90 \Delta R_{\text{long}}$) & **Flattener** ($+0.80 \Delta R_{\text{short}} - 0.60 \Delta R_{\text{long}}$)

### B. Model Ekonometrika Perilaku (OLS Behavioral Models)
- **Deposit Pass-Through Beta:** Regresi OLS suku bunga CASA terhadap BI-Rate ($\beta_{\text{CASA}} \approx 0.1108$, $R^2 = 0.9563$) dan Deposito 3M terhadap *Interbank 3M Rate* ($\beta_{\text{TD}} \approx 0.7584$, $R^2 = 0.9933$).
- **Core vs Non-Core CASA Ratio:** Estimasi proporsi saldo CASA yang stabil (*sticky*, `65.92%`) untuk dialokasikan ke bucket tenor menengah hingga 5 tahun, sementara *Non-Core* (`34.08%`) ditempatkan di bucket `Overnight` & `1D - 1M`.
- **Conditional Prepayment Rate (CPR):** Regresi sensitivitas pelunasan kredit dipercepat terhadap insentif *refinancing* ($\max(0, c_{\text{kredit}} - y_{\text{SBN 5Y}})$).

### C. Pengukuran IRRBB ($\Delta\text{EVE}$, $\Delta\text{NII}$, Duration Gap) & IRS Hedging
- **Economic Value of Equity ($\Delta\text{EVE}$):**
  $$\Delta\text{EVE}_s = \left(\text{PV}_{\text{Assets}, s} - \text{PV}_{\text{Liabilities}, s} + \text{PV}_{\text{IRS}, s}\right) - \text{EVE}_{\text{Baseline}}$$
- **Net Interest Income 12 Bulan ($\Delta\text{NII}$):**
  $$\Delta\text{NII}_s = \sum_{i:\, t_i \le 1} \text{sign}_i \cdot \text{Bal}_i \cdot \Delta r_s(t_i) \cdot (1 - t_i) \cdot \beta_i + \Delta\text{NII}_{\text{IRS}, s}$$
- **Leverage-Adjusted Duration Gap:**
  $$D_{\text{gap}} = D_A - \left(\frac{\text{PV}_L}{\text{PV}_A}\right) D_L - \left(\frac{N_{\text{IRS}}}{\text{PV}_A}\right)\left(D_{\text{fixed}} - D_{\text{float}}\right)$$
- **Pay-Fixed / Receive-Floating IRS:** Dikalibrasi pada *par swap rate* kurva baseline ($\text{PV}_{\text{IRS, base}} = 0$). Saat suku bunga naik, nilai *Mark-to-Market* IRS menjadi positif sehingga meredam kerugian $\Delta\text{EVE}$ dan memangkas *Duration Gap*.

### D. Liquidity Coverage Ratio (LCR) & Stress Testing
$$\text{LCR} = \frac{\text{HQLA Level 1 (Kas, Penempatan BI, SBN MTM)}}{\text{Total 30-Day Cash Outflows} - \min(\text{Inflows}, 75\% \times \text{Outflows})} \times 100\%$$
Dilengkapi simulasi *stress* terhadap *deposit run-off multiplier* dan tekanan valuasi *Mark-to-Market* portofolio SBN akibat kenaikan suku bunga.

---

## 4. Struktur Proyek

```text
ALM-IRRBB-Engine/
├── app/
│   ├── yield_curve.py         # Kalibrasi kurva NSS & 6 skenario shock Basel III / SEOJK
│   ├── behavioral_models.py   # Regresi OLS Deposit Beta (CASA/TD), Core Ratio, & CPR
│   ├── balance_sheet.py       # Pemetaan neraca ke 19 Repricing Buckets & Repricing Gap
│   ├── irrbb_engine.py        # Mesin kalkulasi ΔEVE, ΔNII, Duration Gap, LCR & IRS Hedging
│   └── streamlit_app.py       # Dashboard eksekutif ALCO interaktif (Plotly + Streamlit)
├── data/
│   ├── raw/                   # Data mentah SBN yield, FRED 3M rate, & PDF Lapkeu BRI Oct 2026
│   └── processed/             # 7 file Parquet siap pakai hasil pipeline Tahap 1
├── notebooks/
│   └── 01_alm_irrbb_foundation.ipynb  # Pipeline data preparation & verifikasi Tahap 1
├── requirements.txt
└── README.md
```

---

## 5. Cara Menjalankan Proyek

1. **Aktifkan environment Python dan instal dependensi:**
   ```bash
   conda activate ml_rtx
   pip install -r requirements.txt
   ```

2. **(Opsional) Jalankan ulang pipeline data preparation Tahap 1:**
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_alm_irrbb_foundation.ipynb
   ```

3. **Jalankan Dashboard Eksekutif ALCO (Streamlit):**
   ```bash
   streamlit run app/streamlit_app.py
   ```
