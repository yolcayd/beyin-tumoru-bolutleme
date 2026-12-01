# PROGRESS — İlerleme günlüğü

## Faz 0 — Ortam kurulumu (2026-12-02 00:31 – 00:50)

**Yapılanlar**
- Ortam tespiti: Windows 11 Pro (10.0.26200), i7-12650H (16 mantıksal çekirdek), 15.7 GB RAM,
  NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM, sürücü 610.74).
- `.venv` Python 3.12.10 ile oluşturuldu (sistemde 3.13 varsayılan; 3.12 seçildi çünkü protokol 3.10–3.12 istiyor).
- PyTorch 2.11.0+cu128 resmi index-url ile kuruldu; `torch.cuda.is_available() == True`.
- ultralytics 8.4.224, segmentation-models-pytorch 0.6.0, timm, albumentations 2.0.8 vb. kuruldu,
  `requirements.txt`'ye sabitlendi (torch için index-url notu dosya başında).
- `configs/hardware.yaml`, `configs/protocol.yaml`, `common/utils.py` (protokol yükleme, seed, cihaz),
  klasör yapısı, model README'leri, `.gitignore` (FAZLAR.md dahil), README iskeleti.

**KARAR:** Python 3.12 (3.13 yerine) — FAZLAR.md 3.10–3.12 aralığını şart koşuyor ve ultralytics/smp için en
güvenli sürüm.

**KARAR:** PyTorch CUDA 12.8 wheel'i (cu128) — sürücü CUDA 13.x destekliyor, cu128 geriye uyumlu ve RTX 40
serisi için resmi olarak desteklenen kararlı wheel.

**Not / olası sorun:** Oturum başında GPU'da başka bir projenin işi çalışıyordu
(`C:\projeler\carla-v2i-yaya-uyari ... run_detection_ext.py`, PID 18504, 00:26'da başlamış, GPU %70).
Bu sürece dokunulmadı. Kullanıcı notu (00:40 civarı): CARLA işi ~1 saatte bitecek; Faz 3'teki epoch süresi
ölçümü ve gece eğitiminin başlatılması bu iş bitene kadar (en fazla 90 dk, 5 dk aralıkla nvidia-smi kontrolü)
ertelenecek.

**Not:** Proje OneDrive klasöründe. `data/`, `runs/`, `.venv/` gibi büyük klasörler OneDrive tarafından
eşitlenebilir; eğitim sırasında dosya kilidi sorunları görülürse OneDrive eşitlemesini duraklatmak önerilir.

**Sonraki adım:** Faz 1 — veri hazırlığı ve hasta bazlı ayrım.

**KARAR:** Git global kimliği tanımlı değildi; yalnızca bu depo için yerel `user.name="Yusuf Olcay Dirik"` ve
kullanıcının e-postası ayarlandı (global ayarlara dokunulmadı). `core.autocrlf=false` (yerel).
