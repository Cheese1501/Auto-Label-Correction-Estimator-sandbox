# ALCE — Auto-Label Correction Estimator

Với mỗi ảnh BDD100K và bộ pre-label từ YOLO26, dự đoán chất lượng bộ nhãn (Q), thời gian người sửa (T_sửa P50/P90, T_vẽ_mới), số lỗi, rồi định tuyến ảnh vào **Auto-Accept / Human Correction / Manual**.

- Kế hoạch & bất biến: [PROJECT_PLAN.md](PROJECT_PLAN.md) (nguồn sự thật duy nhất)
- Lịch, phụ thuộc, rủi ro: [docs/ROADMAP.md](docs/ROADMAP.md)

## Cài đặt (dev)

Cần Python ≥ 3.11.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Các nhóm phụ thuộc nặng cài khi cần: `.[data]`, `.[vision]`, `.[vlm]`, `.[train]`, `.[pilot]`, `.[export]`, `.[service]`.
Trên Kaggle torch đã có sẵn nên không nằm trong phụ thuộc lõi.

## Dùng

```bash
alce --help
alce config list
alce config show data
ALCE_ENV=kaggle alce config paths     # PowerShell: $env:ALCE_ENV="kaggle"; alce config paths
```

| Biến môi trường | Ý nghĩa | Mặc định |
|---|---|---|
| `ALCE_ENV` | profile trong `configs/paths.yaml` (`local`, `kaggle`, `server`) | `local` |
| `ALCE_ROOT` | gốc để giải đường dẫn tương đối | thư mục hiện tại |
| `ALCE_CONFIG_DIR` | thư mục config thay thế | `configs/` của repo |

## Kiểm tra

```bash
ruff check . && ruff format --check .
pytest
```

## Quy ước

Làm việc trên nhánh `dev` (`git pull --rebase` trước khi push); `main` chỉ nhận `dev` khi đạt mốc. Commit `P1-T2: ...`, không commit dữ liệu/trọng số/cache. Xem mục 12 của PROJECT_PLAN.md.

## License

AGPL-3.0 (do phụ thuộc Ultralytics YOLO26). Xem [LICENSE](LICENSE).
