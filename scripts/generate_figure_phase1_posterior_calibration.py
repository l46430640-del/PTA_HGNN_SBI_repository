import sys
from pathlib import Path

# Add src/ to python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pta_sbi_hgnn.phase1_benchmark_validation_0522 import main

if __name__ == "__main__":
    import sys
    sys.argv = [sys.argv[0], "--stage", "figures"]
    main()
