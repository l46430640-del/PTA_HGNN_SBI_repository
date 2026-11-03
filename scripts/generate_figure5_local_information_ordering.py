import sys
from pathlib import Path

# Add src/ to python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pta_sbi_hgnn.manuscript_figure_redraw_0520 import _load_json, build_figure5_local_information_ordering, SEPARATION_PATH, RECOVERY_PATH, DEFAULT_OUTPUT_DIR

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate Figure 5 (Local Information Ordering)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()

    sep_payload = _load_json(SEPARATION_PATH)
    rec_payload = _load_json(RECOVERY_PATH)
    build_figure5_local_information_ordering(sep_payload, rec_payload, args.output_dir)
    print(f"Generated Figure 5 (Local Information Ordering) inside {args.output_dir}")

if __name__ == "__main__":
    main()
