"""Pytest fixtures + path setup cho unit test backend recommender.

Các module trong `backend/` import lẫn nhau bằng tên module trần
(`import intent_classes`, `import online_metrics`...), nên ta phải đưa thư mục
`backend/` vào `sys.path` để test import được mà không cần cài package.

Chỉ test các hàm THUẦN (pure) — không load BGE/FAISS/LLM — nên test chạy <1s,
không cần GPU, không cần mạng, không cần file dữ liệu lớn.
"""
import os
import sys

# backend/  (cha của tests/)
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
