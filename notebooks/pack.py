"""Build a single uploadable notebook from this checkout, including only Python source."""

import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
notebook = json.loads((root / "notebooks/khoa_inference.ipynb").read_text(encoding="utf-8"))
archive = io.BytesIO()
with zipfile.ZipFile(archive, "w") as bundle:
    for path in sorted((root / "src").rglob("*.py")):
        entry = zipfile.ZipInfo(path.relative_to(root).as_posix())
        bundle.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
payload = archive.getvalue()
digest = hashlib.sha256(payload).hexdigest()
encoded = base64.b64encode(payload).decode("ascii")

bootstrap = next(cell for cell in notebook["cells"] if cell["source"][0].startswith("roots = "))
bootstrap["metadata"] = {"jupyter": {"source_hidden": True}}
bootstrap["source"] = f'''# Mã Python từ src/ được đóng gói để chạy độc lập trên Colab và Kaggle.
import base64
import hashlib
import io
import tempfile
import zipfile

bundle = base64.b64decode("{encoded}")
assert hashlib.sha256(bundle).hexdigest() == "{digest}"
source_dir = Path(tempfile.mkdtemp(prefix="videoqa-src-"))
with zipfile.ZipFile(io.BytesIO(bundle)) as zf:
    zf.extractall(source_dir)
sys.path.insert(0, str(source_dir))
print("Đã giải nén mã nguồn src/ (SHA-256 xác thực):", source_dir)
'''.splitlines(keepends=True)
notebook["cells"][0]["source"][-1] = (
    "Bản đóng gói này đã kèm sẵn toàn bộ mã nguồn `src/` (SHA-256 xác thực). "
    "Dữ liệu TempCompass (410 video, 1.580 câu hỏi) và checkpoint được tự động lưu/khôi phục qua Google Drive "
    "để không bị mất tiến độ khi Colab ngắt phiên."
)
output = root / "outputs/khoa_colab_kaggle.ipynb"
output.parent.mkdir(exist_ok=True)
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(output)
