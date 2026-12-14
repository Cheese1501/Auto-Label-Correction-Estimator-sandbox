# ALCE · Auto-Label Correction Estimator

ALCE giúp quyết định nên làm gì với nhãn AI của một ảnh giao thông. YOLO26s (fine-tune trên
BDD100K) vẽ khung sơ bộ, mô hình LightGBM **B5c** ước lượng khả năng nhãn có lỗi, nguy cơ sót người
đi bộ và khối lượng chỉnh sửa, rồi một policy đã khóa chọn một trong ba cách:

- **Giữ nguyên** (ACCEPT): chỉ khi chứng minh được rủi ro thấp;
- **Sửa nhãn AI** (CORRECTION): kiểm tra và chỉnh trên khung YOLO;
- **Gán từ đầu** (MANUAL): vẽ lại khi sửa không rẻ hơn.

Ảnh và quyết định có thể chuyển sang CVAT để gán nhãn.

Trên 3.926 ảnh calibration của BDD100K, sửa trên nhãn YOLO theo đề xuất của ALCE tốn **106,4 giây
mô phỏng mỗi ảnh**, so với 189,5 giây khi vẽ lại từ đầu (**tiết kiệm khoảng 44%**). Khi đó không bỏ
qua ảnh sót người nào, và hệ thống chỉ ra đúng 6/10 ảnh thật sự nên vẽ lại. B5c phát hiện ảnh sót
hoặc nhầm người với AUROC 0,896. Nhánh Giữ nguyên hiện đang tắt: 82% ảnh có ít nhất một lỗi đáng
kể, nên chưa chứng minh được giữ nguyên an toàn ở mức rủi ro 5%.

> Mọi thời gian là **giây mô phỏng** từ mô hình chi phí (bảng đơn giá + phân tích độ nhạy), không
> phải thời gian đo trên người gán nhãn.

## Chạy cục bộ

**Yêu cầu:** Python 3.11+, Node.js 22+ và npm. CPU là đủ (Mac dùng `--device mps`, máy có GPU dùng
`--device cuda`). Trên macOS, LightGBM cần OpenMP: `brew install libomp`.

1. Lấy **gói model** từ nhóm, giải nén ở thư mục gốc của repo rồi kiểm tra.
   [Nội dung gói và cách tạo lại](docs/MODEL_PACKAGE.md)

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   python -m pip install -e ".[vision,api]"
   unzip alce-model-package-B5c_context.zip
   alce check-model-package
   ```

2. Chạy backend (FastAPI, cổng 8000):

   ```bash
   alce serve --legacy --web --device cpu
   ```

3. Mở terminal thứ hai và chạy giao diện web:

   ```bash
   cd frontend
   npm ci
   npm run dev
   ```

Mở [http://localhost:5173](http://localhost:5173), tải một ảnh lên (JPEG/PNG) và xem kết quả. Nếu
máy có ảnh BDD100K (đường dẫn trong `configs/paths.yaml`, hoặc đặt `ALCE_PATH_BDD_IMAGES_TRAIN`),
trang hiện thêm 8 ảnh mẫu. Gửi sang CVAT là tùy chọn: sao chép `.env.example` thành `.env`, điền
thông tin CVAT, rồi chạy `alce serve --legacy --web --web-cvat`. Chi tiết giao diện ở
[frontend/README.md](frontend/README.md).

## Ảnh giao diện

Ảnh nền BDD100K được ẩn trong ảnh chụp (`?redact=1`); khung nhãn và số liệu là kết quả thật của
ứng dụng.

### Phân tích một ảnh

![Khung YOLO, quyết định phân luồng, lý do không giữ nguyên và các chỉ số rủi ro](docs/assets/analysis.png)

### Kết quả thực nghiệm

![So sánh B5 và B5c, so sánh các cách làm, kết quả judge VLM](docs/assets/results.png)

### Cách hoạt động

![Quy trình 5 bước, công thức chi phí và kiểm chứng chỉ số công sửa](docs/assets/how-it-works.png)

## Nghiên cứu: judge VLM đọc ảnh

Qwen3-VL-2B được fine-tune LoRA trên 35.785 ảnh có vẽ sẵn khung YOLO, train trên 3 máy (2 Mac M5 và
1 laptop RTX 3050) khoảng 11 giờ. Ghép với B5c, AUROC sót/nhầm người tăng từ 0,896 lên 0,905
(+0,008 [+0,005; +0,012], bootstrap theo ảnh trên calibration). Ở chỗ chặn Giữ nguyên, số ảnh sót
người lọt qua giảm 96 → 83. Judge chưa có trong API (cần khoảng 4 GB bộ nhớ và 2 giây mỗi ảnh);
adapter nằm trong gói model.

## Tái lập từ đầu

Kế hoạch: [PROJECT_PLAN.md](PROJECT_PLAN.md) · Tiến độ: [docs/ROADMAP.md](docs/ROADMAP.md).

```bash
pip install -e ".[dev]"            # lõi: matching, simulator, LightGBM, đánh giá
pip install -e ".[vision]"         # YOLO26s + DINOv3 (GPU)
pip install -e ".[cvat,dashboard,api]"
alce prepare                       # manifest, GT sạch, chia tập chống rò rỉ
alce export-yolo-dataset ; alce train-detector ; alce evaluate-detector
alce predict-detector              # pre-label cho estimator_train/val, calibration, final_test
alce build-targets                 # Hungarian + taxonomy + chi phí mô phỏng + effort E
alce extract-features              # đặc trưng thủ công (+ DINOv3 cho B6/B7)
alce extract-context-features --splits estimator_train,estimator_val,calibration
alce train-estimator               # B4–B7, B5c_context
alce tune-gate ; alce calibrate    # chọn ngưỡng trên estimator_val, kiểm trên calibration
alce evaluate ; alce sensitivity
alce export-model-package          # gói model để chia sẻ ngoài Git
```

`python -m alce.pipeline <lệnh>` tương đương `alce <lệnh>`. Notebook Kaggle cho các bước nặng nằm
trong `kaggle/`. Dashboard Streamlit cũ vẫn chạy được: `streamlit run dashboard/app.py`.

| Biến môi trường | Ý nghĩa | Mặc định |
|---|---|---|
| `ALCE_ENV` | profile trong `configs/paths.yaml` (`local`, `kaggle`, `server`) | `local` |
| `ALCE_ROOT` | gốc để giải đường dẫn tương đối | thư mục hiện tại |
| `ALCE_PATH_<KHÓA>` | ghi đè một đường dẫn, vd `ALCE_PATH_MODELS`, `ALCE_PATH_BDD_IMAGES_TRAIN` | — |

## Kiểm tra

```bash
ruff check . && ruff format --check .
pytest -m "not slow"
cd frontend && npm run build
```

## Giấy phép

AGPL-3.0 (do phụ thuộc Ultralytics YOLO26). DINOv3 theo DINOv3 License; BDD100K và Jev theo điều
khoản riêng. Model huấn luyện trên BDD100K chỉ dùng cho mục đích phi thương mại. Xem
[LICENSE](LICENSE).
