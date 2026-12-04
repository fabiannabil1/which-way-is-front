# Heading 360° yang konsisten antar-frame: paper 1

Arsip PDF draf paper 1 (IEEEtran, 7 halaman, status 2026-12-04) untuk disimpan. Sumber LaTeX, kode, dan data eksperimen tidak ada di sini; semua angka di paper berasal dari
`experiment/runs/` di folder riset utama.

**Masalah.** Robot differential-drive dilacak kamera atap dengan YOLO11n-OBB dua kelas (`robot`, `depan`).
Sudut kotak OBB hanya terdefinisi modulo 180°, jadi arah hadap 360° diambil dari bagian 'depan' yang terdeteksi.
Saat gambar blur, 'depan' hilang atau terdeteksi di ujung yang salah, sehingga arah terbalik 180° selama beberapa frame
dan controller membelokkan robot ke arah yang salah.

PDF: [Two-Hypothesis Decoding for Temporally Consistent 360-Degree Heading from Lightweight Oriented Object Detectors in Overhead-Camera Robot Localization.pdf](Two-Hypothesis%20Decoding%20for%20Temporally%20Consistent%20360-Degree%20Heading%20from%20Lightweight%20Oriented%20Object%20Detectors%20in%20Overhead-Camera%20Robot%20Localization.pdf)

## Paper 1: decoder HMM dua hipotesis
*Two-Hypothesis Decoding for Temporally Consistent 360° Heading from Lightweight Oriented Object Detectors in Overhead-Camera Robot Localization*

- **Yang diangkat:** pilihan depan/belakang diperlakukan sebagai variabel laten diskret. HMM dengan dua state (θ dan θ+π)
  menggabungkan bukti bagian 'depan', arah gerak, dan prior rotasi, lalu didekode dengan Viterbi fixed-lag. Tanpa pelatihan,
  sekitar 0,03 ms per frame.
- **Hasil:** pada simulasi percepatan 2–8× dengan blur sintetis (dua video, parameter dipilih lintas-video), HMM lag 3 membalik
  29 frame dari 14 kondisi, dibanding 83–120 untuk filter kontinuitas dan aturan HOLD. Acc@10 rata-rata lebih tinggi di
  Video A (90,3% vs 86,5%) dan setara di Video B (96,4% vs 96,5%). Pada 72 log closed-loop tidak lebih baik dari filter.
  Kepala visual terlatih (M1) tidak bergeneralisasi antar-video.
- **Batasan:** label semu; kedua video ikut menyumbang frame ke data latih detektor; hanya dua rekaman.
