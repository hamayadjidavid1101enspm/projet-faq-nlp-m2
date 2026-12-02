"""Point d'entrée racine Streamlit — Plateforme FAQ NLP (LDA & BERTopic + RAG).

Délègue directement à `scripts/app_test_lot_a.py:main` afin que les deux commandes
`streamlit run streamlit_app.py` et `streamlit run scripts/app_test_lot_a.py`
lancent la même plateforme unifiée.
"""

from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from app_test_lot_a import main  # noqa: E402

if __name__ == "__main__":
    main()
