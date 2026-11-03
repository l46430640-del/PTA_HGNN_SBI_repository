import sys
from pathlib import Path

# Add src/ to python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pta_sbi_hgnn.meff_mass_bin_attribution_0523 import main

if __name__ == "__main__":
    main()
