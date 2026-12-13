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
import tempfile

bundle = base64.b64decode("{encoded}")
assert hashlib.sha256(bundle).hexdigest() == "{digest}"
source_zip = Path(tempfile.mkdtemp()) / "videoqa.zip"
source_zip.write_bytes(bundle)
sys.path.insert(0, str(source_zip))
'''.splitlines(keepends=True)
notebook["cells"][0]["source"][-1] = (
    "Bản này đã kèm mã nguồn. Ba video mẫu và trọng số Qwen được tải khi cần. "
    "Chọn chế độ tokens để kiểm tra đầu vào trên CPU."
)
output = root / "outputs/khoa_colab_kaggle.ipynb"
output.parent.mkdir(exist_ok=True)
output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(output)
