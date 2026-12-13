"""Последовательно выполнить учебные ноутбуки и сохранить их выводы."""

import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
os.chdir(root)
(root / "results").mkdir(exist_ok=True)
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
paths = [root / name for name in sys.argv[1:]] or sorted(root.glob("0*.ipynb"))
for path in paths:
    print(f"Выполняется {path.name}", flush=True)
    notebook = nbformat.read(path, as_version=4)
    # Берём Python текущего окружения, в том числе при запуске из venv.
    client = NotebookClient(notebook, timeout=1800, kernel_name="python3")
    kernel = client.create_kernel_manager()
    kernel.kernel_spec.argv[0] = sys.executable
    client.execute()
    nbformat.write(notebook, path)
    print(f"Готово: {path.name}", flush=True)
