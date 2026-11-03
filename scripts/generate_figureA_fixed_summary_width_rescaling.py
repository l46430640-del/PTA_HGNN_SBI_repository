import sys
from pathlib import Path

# Add src/ to python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pta_sbi_hgnn.manuscript_figure_redraw_0520 import _load_json, build_appendix_width_rescaling, TIME_SCALING_PATH, DEFAULT_OUTPUT_DIR

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate Appendix Figure A: Width Rescaling")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()

    payload = _load_json(TIME_SCALING_PATH)
    build_appendix_width_rescaling(payload, args.output_dir)
    print(f"Generated Figure A inside {args.output_dir}")

if __name__ == "__main__":
    main()
