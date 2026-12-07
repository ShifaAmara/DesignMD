# SpeciLab: Analisis Link Web (Font, Warna, Gaya Desain, Isi & Gambar) ke File Markdown (.md)

Aplikasi web berbasis Python (Flask) untuk menganalisis sebuah link website (URL): mendeteksi font yang digunakan, palet warna CSS (HEX dan RGB), analisis gaya desain berbasis AI (Google Gemini, Amazon Bedrock, Groq, atau OpenAI dengan fallback lokal), mengekstrak isi halaman beserta daftar gambar, lalu menyimpannya menjadi file Markdown (`.md`) siap unduh.

## Fitur Utama

1. **Analisis Font Website**
   - Mendeteksi font dari Google Fonts / Bunny Fonts, aturan `@font-face`, variabel CSS (`--font-*`), dan deklarasi `font-family` (`Heading`, `Body`, `Monospace`, serta komponen UI).
   - Memberikan 3 rekomendasi font Google Fonts yang selaras.
2. **Ekstraksi Palet Warna (HEX & RGB)**
   - Membaca token CSS (`--*`), `background`, `color`, `border-color`, dan `<meta name="theme-color">`.
   - Menampilkan kartu palet warna interaktif yang dapat diklik untuk menyalin kode HEX (`Copy HEX`) beserta nilai RGB, peran warna, dan proporsinya.
3. **Analisis Gaya Desain Multi-AI + Fallback Lokal**
   - Mendukung **Google Gemini API** (`gemini-4-hydrogen` multimodal teks + gambar hero via `google-genai`), **Amazon Bedrock** (`converse` API di `us-east-1`), **Groq API**, dan **OpenAI-compatible API**.
   - Otomatis beralih ke **Analisis CSS & DOM Lokal** jika kunci AI belum diisi atau gagal diakses (seperti pembatasan pada AWS Academy Learner Lab).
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

2. **Konfigurasi Environment Variables (`.env`):**

   Salin `.env.example` menjadi `.env`:

   ```bash
   copy .env.example .env
   ```

   Pilih salah satu penyedia AI (pada mode `AI_PROVIDER=auto`, aplikasi otomatis mencoba urutan `gemini -> bedrock -> groq -> openai -> lokal`):

   - **Opsi A: Google Gemini API (Direkomendasikan jika AWS Learner Lab membatasi Bedrock)**
     ```env
     AI_PROVIDER=auto
     GEMINI_API_KEY=isi_api_key_dari_google_ai_studio
     GEMINI_MODEL=gemini-4-hydrogen
     ```
   - **Opsi B: Groq API**
     ```env
     GROQ_API_KEY=isi_groq_api_key
     GROQ_MODEL=llama-3.3-70b-versatile
     ```
   - **Opsi C: AWS Amazon Bedrock & Rekognition**
     ```env
     AWS_ACCESS_KEY_ID=isi_access_key
     AWS_SECRET_ACCESS_KEY=isi_secret_key
     AWS_SESSION_TOKEN=isi_jika_memakai_aws_academy_learner_lab
     AWS_REGION=us-east-1
     BEDROCK_MODEL_ID=amazon.nova-pro-v1:0
     ```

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
- `GET /health`: Status server dan daftar penyedia AI yang terkonfigurasi (`{"status": "ok", "ai_providers_configured": [...]}`).
- `GET /sample-site`: Halaman contoh bawaan untuk pengujian lokal.
- `POST /api/analyze-url`: Menerima JSON `{"url": "https://..."}` dan mengembalikan hasil analisis serta tautan unduh `.md`.
- `GET /api/exports/<filename>`: Mengunduh file `.md` hasil ekspor.
