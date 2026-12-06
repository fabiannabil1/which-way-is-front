# Which way is front? Heading 360° robot dari detektor OBB ringan

Jurnal riset di GitHub, masih progres. Arsip PDF **draf** lima paper (IEEEtran, status 2026-12-06). Sumber LaTeX, kode, dan data eksperimen tidak ada di sini;
semua angka di paper berasal dari `experiment/runs/` di folder riset utama. Paper 1 masih berbasis simulasi dan video yang sudah ada;
paper 2–5 menambahkan rekaman robot baru (video mentah, tak pernah dipakai melatih detektor) dengan ground truth dari marker ArUco.

**Masalah.** Robot differential-drive dilacak kamera atap dengan YOLO11n-OBB dua kelas (`robot`, `depan`). Sudut kotak OBB
hanya terdefinisi modulo 180°, jadi arah hadap 360° diambil dari bagian 'depan' yang terdeteksi. Saat gambar blur atau robot
tertutup, 'depan' hilang atau muncul di ujung yang salah: arah terbalik 180° dan controller membelokkan robot ke arah yang salah.

| # | Paper | Hlm | Inti hasil | |
|---|---|---|---|---|
| 1 | Two-Hypothesis Decoding (HMM dua hipotesis) | 7 | positif pada simulasi blur, setara filter pada log fisik | [PDF](Paper%201%20-%20Two-Hypothesis%20Decoding%20for%20Temporally%20Consistent%20360-Degree%20Heading%20from%20Lightweight%20Oriented%20Object%20Detectors%20in%20Overhead-Camera%20Robot%20Localization.pdf) |
| 2 | Control-Aware Resolution (HMM + tanda perintah roda) | 5 | positif bila 'depan' sering hilang, tanpa gain bila 'depan' andal | [PDF](Paper%202%20-%20Control-Aware%20Resolution%20of%20the%20180-Degree%20Heading%20Ambiguity%20for%20Robots%20Localized%20by%20Lightweight%20Oriented%20Detectors.pdf) |
| 3 | Self-Training the Front-Part Detector | 4 | negatif (dengan analisis penyebab) | [PDF](Paper%203%20-%20Can%20a%20Temporal%20Heading%20Decoder%20Supervise%20Its%20Own%20Detector%20-%20Self-Training%20the%20Front-Part%20Detector%20of%20an%20Overhead%20Robot%20Tracker.pdf) |
| 4 | Neural HMM (decoder dilatih end-to-end) | 4 | negatif di data lama; positif di data yang lebih sulit + perintah roda | [PDF](Paper%204%20-%20When%20Does%20End-to-End%20Training%20Help%20a%20Two-Hypothesis%20Heading%20Decoder%20-%20A%20Neural%20HMM%20for%20360-Degree%20Heading.pdf) |
| 5 | Field Study: kapan perlu penalaran temporal | 9 | aturan HOLD sederhana cukup; HOLD+ω untuk oklusi saat berputar | [PDF](Paper%205%20-%20When%20Does%20a%20Robot%20Need%20Temporal%20Reasoning%20to%20Know%20Which%20Way%20It%20Faces%20-%20A%20Field%20Study%20of%20360-Degree%20Heading.pdf) |

## Paper 1: decoder HMM dua hipotesis
Pilihan depan/belakang diperlakukan sebagai variabel laten diskret: HMM dua state (θ dan θ+π) menggabungkan bukti 'depan',
arah gerak, dan prior rotasi, lalu didekode dengan Viterbi fixed-lag, tanpa pelatihan (sekitar 0,03 ms per frame).
Pada simulasi percepatan 2–8× dengan blur sintetis (dua video, parameter dipilih lintas-video), HMM lag 3 membalik 29 frame
dari 14 kondisi, dibanding 83–120 untuk filter kontinuitas dan HOLD. Pada 72 log closed-loop tidak lebih baik dari filter.
*Batasan:* label semu; kedua video ikut menyumbang frame ke data latih detektor.

## Paper 2: tanda perintah roda sebagai bukti arah gerak
Pelacak hewan/kendaraan mengasumsikan objek bergerak maju; robot yang dikendalikan sering mundur, tetapi tahu tanda perintah
rodanya sendiri. Tanda itu (setelah stabil 5 frame, ±210 ms) dimasukkan ke HMM. Pada 72 log fisik: salah 3,04% vs 4,20%
(HMM tanpa perintah) dan 11,12% (per-frame). Pada 32 sesi baru dengan marker ArUco (78 564 frame): keduanya 0,12–0,15%
(tanpa gain); bila 'depan' dihapus 95% secara bersemburan: 1,30% → 0,26%.

## Paper 3: bisakah decoder temporal melatih detektornya sendiri?
Label 'depan' otomatis dari HMM offline → fine-tune YOLO. Pilot: self-training naif sama baiknya; gain berasal dari adaptasi
domain. Diulang pada 32 sesi ber-marker × 3 seed: label HMM/perintah mengurangi 'depan' hilang (b0 473–569 → cmd 115–242
frame) tetapi menambah 'depan' di ujung salah (1–8 → 22–63); setelah decoder temporal tidak ada yang mengalahkan detektor
terpasang (16 frame salah). Catatan reprodusibilitas: Ultralytics 8.4.67 mengabaikan `seed` untuk dataloader.

## Paper 4: Neural HMM
Biaya HMM jadi parameter terlatih (+ skor visual), dilatih dengan loss CRF linear-chain. Di data lama negatif: data latih
hampir tanpa frame ambigu (10,7 dan 12,0 frame salah vs 8 tanpa latih). Pada rekaman baru dengan 'depan' dihapus bersemburan
dan robot mundur: 1,64% → 0,06%; dengan bukti gerak berarah perintah roda menjadi decoder terbaik (0,003%, dan 0,14% saat
'depan' hilang 80%).

## Paper 5: studi lapangan pada rekaman yang tak pernah dilihat detektor
7 sesi baru (24 222 frame) + 3 sesi ber-marker. 'Depan' hampir tidak pernah di ujung salah tetapi hilang sampai 25% frame.
Aturan HOLD (tahan arah terakhir pada sumbu kotak sekarang) salah 0,12% frame ber-marker, setara HMM+perintah dan lebih baik
dari semua metode berasumsi maju (3,3–11,5%). HOLD gagal bila robot berputar ≥90° saat tertutup (73–100% jendela);
HOLD+ω (rambatkan dengan laju putar dari perintah roda) menurunkan ke 0–14%. Pada robot live dengan penutup virtual: 0 dari
1 790 frame tertutup salah. Dalam loop tertutup (coverage path planning), heading per-frame membuat robot melaju terbalik di
setiap sesi; HOLD+ω tidak pernah.

## Batasan bersama
Satu robot, satu ruangan, satu kamera. Oklusi sebagian besar disimulasikan atau digambar; oklusi fisik baru 12 jendela.
Aturan HOLD+ω dirancang setelah melihat hasil oklusi simulasi (dinyatakan eksplisit di paper 5).
