import sys
from pathlib import Path

# Add src/ to python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pta_sbi_hgnn.phase7g_summary_family_ablation_0604 import main

if __name__ == "__main__":
    main()
