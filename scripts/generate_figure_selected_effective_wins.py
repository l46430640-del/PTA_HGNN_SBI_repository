import sys
from pathlib import Path

# Add src/ to python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pta_sbi_hgnn.effective_basis_paired_bootstrap_0522 import main

if __name__ == "__main__":
    main()
