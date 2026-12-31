# Data Simulasi - Autonomous Vehicle Control System (AVCS)

Direktori ini berisi data satu **sesi simulasi mengemudi perkotaan** berdurasi
60 detik dengan laju sampel 10 Hz (601 frame). Data dipakai untuk pengujian
algoritme kontrol, persepsi, dan keselamatan kendaraan otonom.

## Struktur direktori

```
simulation_data/
├── README.md
├── environments/                 # referensi ke ../environments/
│   ├── README.md
│   ├── urban/environment_reference.json
│   ├── highway/environment_reference.json
│   ├── rural/environment_reference.json
│   └── parking/environment_reference.json
├── vehicle_states/
│   ├── vehicle_position.csv      # frame, timestamp_s, x_m, y_m, z_m
│   ├── vehicle_velocity.csv      # speed_mps, speed_kmh, vx, vy, vz
│   ├── vehicle_acceleration.csv  # longitudinal, lateral, ax, ay, az
│   └── vehicle_orientation.csv   # yaw, pitch, roll, heading
├── traffic/
│   ├── traffic_objects.csv       # objek terdeteksi (2 Hz): posisi, jarak, laju relatif
│   └── traffic_lights.csv        # status lampu TL-001 dan TL-002 (1 Hz)
├── weather/
│   ├── sunny.json                # cuaca sesi ini
│   ├── rainy.json                # alternatif untuk uji regresi
│   └── foggy.json                # alternatif untuk uji regresi
├── control_commands/
│   ├── steering.csv              # sudut setir (derajat) dan lajunya
│   ├── throttle.csv              # posisi gas (persen)
│   └── braking.csv               # persen rem dan tekanan (bar)
├── scenarios/
│   ├── scenario_001.json         # dijalankan: ikuti kendaraan + berhenti lampu merah
│   ├── scenario_002.json         # dijalankan: deteksi pejalan kaki di zebra cross
│   └── scenario_003.json         # terdefinisi: pengereman darurat saat hujan
└── results/
    ├── simulation_metrics.csv    # metrik per frame (kecepatan, jerk, TTC, dsb.)
    └── simulation_summary.json   # ringkasan dan vonis akhir
```

## Ringkasan sesi AVCS-SIM-2026-0001

| Besaran | Nilai |
| --- | --- |
| Lingkungan | urban (Jl. Sudirman Raya), cuaca cerah |
| Durasi / frame | 60,0 s / 601 frame @ 10 Hz |
| Jarak tempuh | 503.0 m |
| Kecepatan rata-rata / maksimum | 30.2 km/jam / 49.7 km/jam |
| Waktu stasioner (lampu merah) | 8.7 s |
| Jarak bumper minimum ke kendaraan depan | 11.35 m |
| TTC minimum | 8.60 s |
| Tabrakan / pelanggaran | 0 / 0 |
| Hasil akhir | PASS |

## Format dan konvensi

- Kolom `frame` dan `timestamp_s` mengikat semua CSV pada deret waktu yang sama.
- `relative_velocity_mps` pada traffic_objects = kecepatan objek dikurangi kecepatan
  ego pada sumbu jalan; nilai negatif berarti objek mendekat.
- `gap_to_lead_center_m` adalah jarak pusat-ke-pusat ke OBJ-001; jarak bumper =
  nilai ini dikurangi 4,65 m.
- `ttc_s` diisi kosong bila tidak ada laju penutupan (tidak mendekat).
- Satuan SI: meter, detik, m/s, derajat. Kunci JSON dan kolom CSV berbahasa Inggris
  teknis; teks deskriptif berbahasa Indonesia.

## Relasi dengan folder environments/

Data lingkungan lengkap (peta, kondisi jalan, sensor, skenario, anotasi) berada di
`../environments/`. Folder `environments/` di dalam direktori ini hanya memuat
berkas referensi, lihat `environments/README.md`.
