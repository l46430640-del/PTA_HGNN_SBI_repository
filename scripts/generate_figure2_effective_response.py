import sys
from pathlib import Path

# Add src/ to python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pta_sbi_hgnn.manuscript_figure_redraw_0520 import _load_json, build_figure2_response, PARAMETER_RESPONSE_PATH, DEFAULT_OUTPUT_DIR

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate Figure 2: Effective Response")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()

    payload = _load_json(PARAMETER_RESPONSE_PATH)
    build_figure2_response(payload, args.output_dir)
    print(f"Generated Figure 2 inside {args.output_dir}")

if __name__ == "__main__":
    main()
