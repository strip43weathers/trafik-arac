# staj4 — Qwen2.5-VL Trafik Olay Doğrulama Mikroservisi

Trafik izleme sistemlerinden (ör. YOLO/ByteTrack tabanlı dış tespit hattından) gelen şüpheli kamera karelerini **`Qwen2.5-VL-3B-Instruct-Traffic`** (4-bit NF4) görsel-dil modeliyle isteğe bağlı (*on-demand*) doğrulayan ve analiz eden FastAPI mikroservisi.

- **8 GB VRAM Koruması (RTX 4060 uyumlu):** Model uygulama başlangıcında `lifespan` ile yalnızca **1 kez** yüklenir (~2.3 GB VRAM). Eşzamanlı analiz istekleri tek bir `asyncio.Lock` kuyruğu arkasında `run_in_threadpool` ile sırayla çalıştırılır ve her çıkarım sonunda geçici CUDA önbelleği temizlenir.
- **Disksiz Bellek İçi İşleme:** Gönderilen görseller diske yazılmadan doğrudan RAM üzerinde `PIL.Image` / `numpy.ndarray` olarak işlenir.
- **Standart Olay Tipleri (`event_type`):** `normal_traffic`, `stopped_vehicle`, `accident`, `fire_smoke`, `debris`, `congestion`, `other`.

---

## 1. Kurulum (`staj4` — Python 3.12 + CUDA)

```powershell
# 1. Conda ortamını oluşturun ve etkinleştirin
conda create -n staj4 python=3.12 -y
conda activate staj4

# 2. CUDA destekli PyTorch kurulumunun ardından proje bağımlılıklarını yükleyin
pip install -r requirements.txt
```

Model ağırlıklarının proje kök dizininde `models/Qwen2.5-VL-3B-Instruct-Traffic` altında bulunması beklenir (veya `VLM_MODEL_PATH` ile özelleştirilebilir).

---

## 2. Servisi Çalıştırma

8 GB VRAM sınırını aşmamak için sunucuyu **tek worker (`--workers 1`)** ile başlatın:

```powershell
uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1
```

---

## 3. Ortam Değişkenleri

| Değişken | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `VLM_MODEL_PATH` | `models/Qwen2.5-VL-3B-Instruct-Traffic` | Yüklenecek yerel VLM model klasörü yolu. |
| `VLM_DEVICE` | `cuda:0` | Modelin konumlandırılacağı cihaz (`cuda:0`, `cpu` vb.). |
| `CORS_ORIGINS` | `*` | Virgülle ayrılmış izinli origin listesi. `*` kullanıldığında `allow_credentials=False`, açık origin listesi verildiğinde (ör. `http://localhost:3000,https://panel.local`) `allow_credentials=True` uygulanır. |
| `MAX_IMAGE_SIZE_MB` | `15` | `/analyze` ve `/analyze/base64` için izin verilen maksimum görsel boyutu (MB). Aşıldığında `413 Payload Too Large` döner. |

PowerShell üzerinde örnek kullanım:

```powershell
$env:CORS_ORIGINS = "http://localhost:3000"
$env:MAX_IMAGE_SIZE_MB = "15"
uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1
```

---

## 4. API Uç Noktaları

### `GET /health`
Modelin yüklenme durumunu, aktif GPU adını, izin verilen maksimum dosya boyutunu ve anlık CUDA VRAM kullanımını (MB) döndürür.

### `POST /analyze` (`multipart/form-data`)
- **Parametreler:**
  - `file` *(zorunlu)*: Görsel dosyası (`JPG`, `PNG`, `WEBP` vb.)
  - `event_id` *(opsiyonel)*: Dış sistem olay kimliği (ör. `EVT-001`)
  - `alert_description` *(opsiyonel)*: Doğrulanacak ihbar metni. Boş bırakılırsa görsel üzerinde genel trafik olayı analizi yapılır.
  - `max_width` *(opsiyonel, varsayılan `1280`)*, `max_height` *(opsiyonel, varsayılan `720`)*, `max_new_tokens` *(opsiyonel, varsayılan `128`)*
- **Hata Kodları:** `400 Bad Request` (bozuk/geçersiz görsel), `413 Payload Too Large` (`MAX_IMAGE_SIZE_MB` aşımı).
- **Örnek Yanıt (`200 OK`):**
  ```json
  {
    "event_id": "EVT-001",
    "confirmed": true,
    "event_type": "stopped_vehicle",
    "confidence": "medium",
    "explanation": "The image shows a vehicle parked on the left side of the road, which matches the description.",
    "elapsed_ms": 4410.5,
    "analyzed_at": "2026-12-24T15:45:00+03:00"
  }
  ```

### `POST /analyze/base64` (`application/json`)
JSON gövdesiyle çalışan istemciler için alternatif uç nokta (`data:image/jpeg;base64,...` veya ham Base64 destekler):
```json
{
  "event_id": "EVT-002",
  "image_base64": "<BASE64_GORSEL>",
  "alert_description": "There is a vehicle stopped on the left side of the road."
}
```

### `GET /demo`
Tarayıcı üzerinden hem **bilgisayardan sürükle-bırak/dosya seçme** ile kendi görselinizi hem de `test_images/` altındaki örnek şüpheli kamera karelerini **"Analiz Talep Et"** butonuyla canlı test edebileceğiniz simülasyon arayüzü (`http://127.0.0.1:8000/demo`).

### `GET /docs`
Etkileşimli OpenAPI / Swagger UI dokümantasyonu (`http://127.0.0.1:8000/docs`).

---

## 5. Komut Satırı (CLI) Kullanımı

FastAPI servisi dışında doğrudan terminalden tekil testler için:

```powershell
python Multimodal-Intelligent-Traffic-Surveillance-Dataset-Models/inference.py `
  --mode verify `
  --image_path test_images/a.jpg `
  --question "There is a vehicle stopped on the left side of the road."
```
