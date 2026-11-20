import sys
from pathlib import Path

# Permet aux tests d'importer les modules de src/
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
