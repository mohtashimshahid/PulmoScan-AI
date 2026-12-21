"""PulmoScan AI: local research demo (Gradio).

  python app.py                          # model from runs/r18_50pt
  python app.py --run runs/<run-name>    # another 2.5D run

The UI lives in src/ui/ (layout.py = tabs and wiring, components.py = visual pieces,
predictor.py = model + Grad-CAM). NOT FOR CLINICAL USE.
"""
import argparse

from src.ui.layout import build_demo, launch
from src.ui.predictor import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/r18_50pt")
    ap.add_argument("--baseline", default="runs/diameter_baseline")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    launch(build_demo(Predictor(args.run), baseline_dir=args.baseline), port=args.port)


if __name__ == "__main__":
    main()
