# SpeciLab: Analisis Link Web (Font, Warna, Gaya Desain, Isi & Gambar) ke File Markdown (.md)

Aplikasi web berbasis Python (Flask) untuk menganalisis sebuah link website (URL): mendeteksi font yang digunakan, palet warna CSS (HEX dan RGB), gaya desain (struktur layout, tema, sudut, elevasi), mengekstrak isi halaman beserta daftar gambar, lalu menyimpannya menjadi file Markdown (`.md`) siap unduh.

## Fitur Utama

1. **Analisis Font Website**
   - Mendeteksi font dari Google Fonts / Bunny Fonts, aturan `@font-face`, variabel CSS (`--font-*`), dan deklarasi `font-family` (`Heading`, `Body`, `Monospace`, serta komponen UI).
   - Memberikan 3 rekomendasi font Google Fonts yang selaras.
2. **Ekstraksi Palet Warna (HEX & RGB)**
   - Membaca token CSS (`--*`), `background`, `color`, `border-color`, dan `<meta name="theme-color">`.
   - Menampilkan kartu palet warna interaktif yang dapat diklik untuk menyalin kode HEX (`Copy HEX`) beserta nilai RGB, peran warna, dan proporsinya.
3. **Analisis Gaya Desain (Amazon Bedrock + Fallback Lokal)**
   - Menggunakan **Amazon Bedrock** (`converse` API di `us-east-1`) jika kredensial AWS aktif di `.env`.
   - Otomatis beralih ke **Analisis CSS & DOM Lokal** jika akses Bedrock tidak tersedia atau saat memakai AWS Academy Learner Lab tanpa error.
4. **Ekstraksi Isi Halaman & Daftar Gambar**
   - Mengambil judul halaman, deskripsi meta, navigasi utama, struktur heading (`H1`-`H3`), ringkasan isi paragraf, tombol CTA, dan daftar gambar (`og:image` + `<img>`), serta dimensi gambar utama via **Pillow** (plus OCR **Amazon Rekognition** jika kredensial AWS aktif).
5. **Ekspor ke File Markdown (`.md`)**
   - Laporan lengkap otomatis tersimpan di folder `exports/` dan dapat langsung dipratinjau, disalin (`Salin Markdown`), atau diunduh (`Unduh File .md`).

## Struktur File

```text
design-inspector/
├── app.py
├── analyzer.py
├── requirements.txt
├── .env.example
├── README.md
├── test_app.py
├── exports/
├── static/
│   └── style.css
└── templates/
    └── index.html
```

## Cara Menjalankan di Lokal

1. **Instal dependensi Python:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Konfigurasi Environment Variables (`.env`, opsional):**

   Salin `.env.example` menjadi `.env`:

   ```bash
   copy .env.example .env
   ```

   Isi kredensial AWS bila ingin mengaktifkan Amazon Bedrock dan Amazon Rekognition. Tanpa `.env`, aplikasi tetap berjalan penuh dengan mode analisis lokal.

3. **Jalankan server Flask:**

   ```bash
   python app.py
   ```

   Buka browser dan kunjungi `http://127.0.0.1:5000`. Klik **Coba Contoh Link** lalu **Analisis Link Web** untuk menguji langsung.

4. **Jalankan pengujian otomatis:**

   ```bash
   python test_app.py
   ```

## Endpoint API

- `GET /`: Halaman utama aplikasi web.
- `GET /health`: Health check server (`{"status": "ok"}`).
- `GET /sample-site`: Halaman contoh bawaan untuk pengujian lokal.
- `POST /api/analyze-url`: Menerima JSON `{"url": "https://..."}` dan mengembalikan hasil analisis serta tautan unduh `.md`.
- `GET /api/exports/<filename>`: Mengunduh file `.md` hasil ekspor.
