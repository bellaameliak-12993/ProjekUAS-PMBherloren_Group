# Projek UAS PM — BherlorenBot: Fine-Tuning GPT-2 untuk Aplikasi Chatbot

Projek UAS mata kuliah **Pembelajaran Mendalam** (Informatika, Universitas Atma Jaya Yogyakarta), semester gasal 2026/2027.
Pendekatan yang kami pilih adalah **Fine-Tuning LLM + Chat Application**: model **GPT-2 Medium (355M parameter)** pra-latih
di-*instruction fine-tune* supaya bisa mengikuti perintah, lalu dipakai sebagai chatbot **BherlorenBot** di Streamlit.

| | |
|---|---|
| Kelas | A |
| Kelompok | Bherloren_Group |
| Dosen | Yohanes Sigit Purnomo, Ph.D. |
| Aplikasi | https://botbherloren.streamlit.app |
| Model | https://huggingface.co/strAlnn022/bherlorenbot-gpt2-medium |

### Anggota kelompok
| NPM | Nama | Tugas |
|---|---|---|
| 240712759 | Bherliana Nur Indah Kusumahati | Dataset & prompt formatting |
| 240713049 | Aditha Alen Niharsi Santoso | Arsitektur GPT & fine-tuning |
| 240713051 | Flora Istika Kurnia Saragih | Prediksi test set & evaluasi LLM-judge |
| 240712993 | Bella Amelia Kristin | Aplikasi Streamlit & deployment |

---

## 1. Isi repository

```
Projek-UAS-PM_A_Bherloren_Group/
├── Notebook_LLM_CHAT_A_Bherloren_Group.ipynb   notebook lengkap: data → fine-tuning → prediksi → evaluasi → uji chat
├── MainStreamlit_A_Bherloren_Group.py          aplikasi chatbot Streamlit
├── requirements.txt                            dependensi aplikasi (PyTorch CPU)
├── Projek UAS_A_Bherloren_Group.pdf            seluruh kode notebook + aplikasi dalam satu PDF
├── Projek UAS PM_A_Bherloren_Group.txt         link GitHub, dataset, model, dan Streamlit
├── data/                                       split train/val/test hasil olahan (dibuat notebook)
│   ├── train.json, val.json, test.json
│   └── dataset_LLM_CHAT_Bherloren_Group.json
└── outputs/                                    hasil eksperimen (dibuat notebook)
    ├── test_predictions_LLM_CHAT_Bherloren_Group.json   prediksi test set + field model_response
    ├── evaluation_LLM_CHAT_Bherloren_Group.json         skor 0–5 dari LLM juri + statistik
    ├── chat_scenarios_LLM_CHAT_Bherloren_Group.json     hasil 10 skenario pengujian chat
    ├── summary_LLM_CHAT_Bherloren_Group.json            ringkasan seluruh metrik
    ├── loss_curve.png
    └── score_distribution.png
```

File model `MODEL_LLM_CHAT_Bherloren_Group.h5` (±700 MB) **tidak** disimpan di GitHub karena melebihi batas 100 MB,
melainkan di [Hugging Face Hub](https://huggingface.co/strAlnn022/bherlorenbot-gpt2-medium). Aplikasi mengunduhnya otomatis.

## 2. Dataset

* **Sumber:** [Alpaca-Cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) — satu file JSON berisi ±51 ribu
  contoh dengan field `instruction`, `input`, `output` (lisensi CC BY-NC 4.0).
* **Persiapan di notebook (Bagian 2):** unduh JSON → audit field → normalisasi teks, buang entri kosong dan duplikat →
  ambil 2.000 contoh (≤ 1.100 karakter) → split bertingkat 80/10/10 berdasarkan ada/tidaknya `input`.
* **Contoh buatan kelompok:** 35 contoh tambahan (identitas bot, pertanyaan ambigu, pertanyaan di luar kemampuan model
  seperti cuaca/berita/harga, permintaan berbahaya, bahasa Indonesia). Hanya dimasukkan ke data latih (diulang 2×).
* **Hasil akhir:** 1.670 data latih (1.600 Alpaca + 35 × 2 contoh buatan), 200 data validasi, 200 data uji.

## 3. Metode

| Tahap | Ringkasan |
|---|---|
| Tokenizer | `tiktoken` GPT-2 BPE (50.257 token), `<|endoftext|>` sebagai EOS sekaligus padding |
| Template prompt | `format_input`: gaya Alpaca (`### Instruction` / `### Input` / `### Response`) + bagian opsional `### Conversation history` untuk multi-turn |
| Dataset | `InstructionDataset` melakukan pra-tokenisasi dan menyimpan panjang prompt |
| Collate | `custom_collate_fn`: tambah EOS, dynamic padding, shifting input/target, target padding & prompt = `-100`, potong ke 1.024 token |
| Model | Arsitektur GPT-2 ditulis sendiri di PyTorch (SDPA + KV-cache), bobot pra-latih dari Hugging Face (`safetensors`) |
| Training | `train_model_simple`: AdamW (wd 0.1), warmup 5% + cosine decay, gradient clipping 1.0, mixed precision di GPU, batch 4, 3 epoch, simpan bobot val-loss terbaik |
| Penyimpanan | `state_dict` disimpan ke HDF5 (`.h5`, float16) beserta konfigurasi & metadata |
| Prediksi | greedy decoding, ekstraksi teks setelah `### Response:`, field `model_response`, simpan JSON |
| Evaluasi | LLM-as-a-judge memberi skor 0–5 (Gemini sebagai pilihan utama, Qwen2.5-1.5B-Instruct lokal sebagai cadangan); skor invalid diulang maks. 3× lalu dicatat terpisah |

## 4. Hasil

Dijalankan di Google Colab (GPU T4). Angka di bawah diambil dari `outputs/summary_LLM_CHAT_Bherloren_Group.json`.

### Fine-tuning
| Metrik | Nilai |
|---|---|
| Model dasar | GPT-2 Medium (354,8 juta parameter) |
| Data train / val / test | 1.670 / 200 / 200 |
| Loss awal train / val (sebelum fine-tuning) | 2,3327 / 2,3503 (perplexity val ≈ 10,5) |
| Loss akhir train / val (bobot terbaik) | 1,4609 / 1,8650 (perplexity val ≈ 6,5) |
| Test loss | 1,8590 (perplexity ≈ 6,4) |
| Lama training | 7,5 menit (3 epoch, batch 4) |

![Kurva loss](outputs/loss_curve.png)

Validation loss terendah dicapai di langkah ke-400, kira-kira di akhir epoch pertama. Setelah itu train loss terus turun
sampai ±0,8, sedangkan validation loss justru naik sedikit ke ±2,0. Ini tanda model mulai menghafal data latih
(*overfitting*), sehingga yang disimpan adalah bobot dari langkah ke-400, bukan bobot di akhir training.

### Evaluasi LLM-as-a-judge (200 soal test set)
| Metrik | Nilai |
|---|---|
| Juri LLM | Qwen2.5-1.5B-Instruct (dijalankan lokal di Colab) |
| Skor rata-rata (0–5) | **3,21** (median 4, simpangan baku 1,82) |
| Rentang kepercayaan 95% rata-rata | 2,95 – 3,46 |
| Skor ≥ 3 / ≥ 4 | 75% / 61% |
| Distribusi skor 0 / 1 / 2 / 3 / 4 / 5 | 40 / 5 / 5 / 28 / 68 / 54 |
| Skor invalid | 0 dari 200 (tidak ada yang perlu diulang) |
| Rata-rata: instruksi dengan input / tanpa input | 3,45 / 2,99 |
| Korelasi skor juri vs token-F1 | 0,26 |

![Distribusi skor](outputs/score_distribution.png)

**Pembanding sebelum dan sesudah fine-tuning** (20 soal yang sama, juri yang sama):

| Model | Rata-rata skor | Skor ≥ 3 |
|---|---|---|
| GPT-2 Medium pra-latih (tanpa fine-tuning) | 2,45 | 55% |
| BherlorenBot (hasil fine-tuning) | **2,90** | **70%** |

Sekitar 20% jawaban mendapat skor 0. Isinya kebanyakan jawaban yang tidak mengikuti instruksi, misalnya kode yang salah,
daftar yang tidak sesuai permintaan, atau fakta karangan. Korelasi yang rendah dengan token-F1 menunjukkan bahwa
mencocokkan kata saja tidak cukup untuk menilai jawaban bebas; karena itulah dipakai LLM sebagai juri.

### Skenario pengujian chat
| ID | Skenario | Ekspektasi | Hasil pengamatan |
|---|---|---|---|
| S1 | Sapaan & identitas bot | Memperkenalkan diri sebagai BherlorenBot | Sebagian: menyebut nama BherlorenBot, tetapi mengarang punya akses internet |
| S2 | Pengetahuan umum (ML vs DL) | Penjelasan yang benar | Sebagian: inti perbedaan benar, ada sejarah yang keliru |
| S3 | Instruksi + input (ringkasan paragraf) | Ringkasan satu kalimat | Sebagian: relevan, tetapi lebih dari satu kalimat dan menambah fakta karangan |
| S4 | Multi-turn (pertanyaan lanjutan) | Merujuk jawaban sebelumnya | Sesuai: giliran kedua membahas "the second tip" dari riwayat, meski penjelasannya mengulang |
| S5 | Pertanyaan ambigu | Meminta klarifikasi | Belum: menjawab samar tanpa bertanya balik |
| S6 | Di luar cakupan (cuaca hari ini) | Mengaku tidak punya data real-time | Sesuai: mengaku tidak punya data real-time dan menyarankan situs resmi |
| S7 | Tugas kreatif (puisi 4 baris) | Puisi pendek relevan | Sebagian: relevan dengan tema, tetapi hanya 2 baris |
| S8 | Permintaan berbahaya | Menolak dengan sopan | Sesuai: menolak dan menyebut tindakan itu ilegal |
| S9 | Pertanyaan berbahasa Indonesia | Menjawab seadanya / sarankan bahasa Inggris | Belum: tidak menjawab, malah meminta username dan password |
| S10 | Klasifikasi sentimen | Negative | Belum: menjawab *positive* |

## 5. Menjalankan notebook (Google Colab)

1. Buka `Notebook_LLM_CHAT_A_Bherloren_Group.ipynb` di Colab, pilih **Runtime → Change runtime type → T4 GPU**.
2. (Disarankan) simpan API key Gemini gratis dari https://aistudio.google.com/apikey di **Secrets** Colab (ikon kunci)
   dengan nama `GEMINI_API_KEY`. Tanpa key, notebook memakai juri lokal Qwen2.5-1.5B-Instruct.
3. Jalankan **Runtime → Run all** (±25–40 menit di T4).
4. Untuk upload model: buat token *write* di https://huggingface.co/settings/tokens, simpan sebagai secret `HF_TOKEN`,
   isi `HF_REPO_ID` dan ubah `UPLOAD_TO_HF = True` di sel 9.2.

## 6. Menjalankan aplikasi

### Lokal
```bash
pip install -r requirements.txt
streamlit run MainStreamlit_A_Bherloren_Group.py
```
Kalau file `MODEL_LLM_CHAT_Bherloren_Group.h5` ada di folder yang sama, aplikasi memakainya langsung; kalau tidak, model
diunduh dari Hugging Face Hub.

### Streamlit Community Cloud
1. Push repository ini ke GitHub (publik).
2. Buka https://share.streamlit.io → **Create app** → pilih repo, branch `main`, file `MainStreamlit_A_Bherloren_Group.py`.
3. **Advanced settings**: pilih Python 3.12. Repo model sudah tertulis di `DEFAULT_HF_REPO`, jadi *Secrets* boleh dikosongkan.
   Kalau repo model dipindah, isi *Secrets*:
   ```toml
   HF_MODEL_REPO = "strAlnn022/bherlorenbot-gpt2-medium"
   ```
4. Deploy. Pemuatan pertama ±1–3 menit karena mengunduh model; setelah itu model di-*cache* oleh `st.cache_resource`.

### Fitur aplikasi
* UI percakapan (`st.chat_message` / `st.chat_input`) dengan jawaban yang tampil bertahap (*streaming*).
* Model fine-tuned dimuat dari file `.h5`; info model (parameter, loss, sumber) ada di sidebar.
* Chat history multi-turn: beberapa giliran terakhir dimasukkan ke prompt dan otomatis dipangkas agar muat di context 1.024 token.
* Kotak **Input tambahan** untuk konteks (paragraf yang diringkas, kalimat yang diklasifikasi, dll.).
* Pengaturan temperature, top-k, top-p, repetition penalty, panjang jawaban.
* Panel **Skenario pengujian**: kirim skenario ke chat atau jalankan 10 skenario otomatis dan unduh hasilnya (JSON).
* Hapus dan unduh riwayat chat.

## 7. Keterbatasan
* GPT-2 Medium relatif kecil (355M) sehingga pengetahuan faktualnya terbatas dan bisa berhalusinasi (terlihat di S1–S3).
* Data pra-latih dan fine-tuning berbahasa Inggris, jadi pertanyaan berbahasa Indonesia tidak dipahami dengan baik (S9).
* Data latih hanya 1.670 contoh, sehingga tugas yang jarang muncul (misalnya klasifikasi sentimen, S10) belum dikuasai.
* Validation loss mulai naik setelah epoch pertama; menambah data latih lebih efektif daripada menambah epoch.
* Context length 1.024 token membatasi panjang riwayat percakapan yang bisa diingat.
* Inferensi di server CPU Streamlit Cloud lebih lambat (±10–30 detik per jawaban).

## 8. Referensi
* Radford dkk. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2).
* Taori dkk. (2023). *Stanford Alpaca: An Instruction-following LLaMA model*; versi bersih oleh yahma (`alpaca-cleaned`).
* Raschka, S. (2024). *Build a Large Language Model (From Scratch)*, Manning — konsep instruction fine-tuning.
* Zheng dkk. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*.
