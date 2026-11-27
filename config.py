from pathlib import Path

# ==========================================
# IDENTITAS APLIKASI & PROJECT
# ==========================================

APP_TITLE = "Analisis Pola Pembelian Produk"
APP_SUBTITLE = "Warung Es Durian Nanda"
APP_DESCRIPTION = (
    "Analisis pola pembelian produk menggunakan "
    "Algoritma Apriori dan Association Rule Mining."
)

COURSE_NAME = "INF11121 Penambangan Data"
SEMESTER_LABEL = "Ganjil 2026-2027"

PROJECT_TITLE = (
    "Analisis Pola Pembelian Produk pada Warung Es Durian Nanda "
    "Menggunakan Algoritma Apriori"
)


TEAM_MEMBERS = [
    ("2401020108", "M. Adriansyah", "Ketua"),
    ("2401020128", "Velano Esbi Parsaoran Gultom", "Anggota"),
    ("2401020127", "Farez Ibra Rinaldi Kaban", "Anggota"),
    ("2401020118", "Grantly M.P.M Nainggolan", "Anggota"),
    ("2401020106", "Arif Himawan Aulady", "Anggota"),
]


LEADER_NIM = TEAM_MEMBERS[0][0]
PROPOSAL_FILENAME = f"PropPD_{LEADER_NIM}.pdf"
FINAL_REPORT_FILENAME = f"FinPD_{LEADER_NIM}.pdf"


# ==========================================
# LOKASI FOLDER PROYEK
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "output"

# Data mentah: satu baris = satu nota, kolom produk berisi kuantitas.
DEFAULT_RAW_DATASET = DATA_DIR / "Rekap_Nota_Mentah.csv"

# Data biner hasil preprocessing sebelumnya (tetap didukung).
DEFAULT_DATASET = DATA_DIR / "Data_Siap_Mining.csv"


# ==========================================
# PARAMETER AWAL APRIORI
# ==========================================
#1
MIN_SUPPORT = 0.05

MIN_CONFIDENCE = 0.50

MIN_LIFT = 1.0

MAX_ITEMSET_SIZE = 5


# ==========================================
# KETENTUAN PREPROCESSING DATA TRANSAKSI
# ==========================================

# Association rule memerlukan minimal dua jenis produk dalam satu nota.
MIN_TRANSACTION_ITEMS = 2

# Nota dengan isi identik pada tanggal yang sama dianggap "dicurigai"
# (kemungkinan input ganda) bila memuat minimal sekian jenis produk.
SUSPECT_MIN_ITEMS = 3

# Proporsi data awal (urut waktu) untuk validasi hold-out pada Bab V.
HOLDOUT_TRAIN_FRACTION = 0.70


# ==========================================
# FORMAT HASIL
# ==========================================

EXPORT_ENCODING = "utf-8-sig"

# Produk pendamping: aturan dengan consequent ini perlu dinilai pemilik
# sebelum dijadikan paket promo (air putih tidak layak dijual paket).
COMPANION_ITEMS = ("Air Putih/Es Kosong", "Nasi Putih")
