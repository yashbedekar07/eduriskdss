"""Run the whole pipeline once: prepare data, train, explain, recommend, evaluate.

    python run_all.py          everything (a few minutes)
    python run_all.py --fast   only what the dashboard needs (seconds)
"""
import sys

from src import evaluate, pipeline
from src.data import add_target, load_all, save_processed


def main():
    print("1/3 Preparing data")
    save_processed(add_target(load_all()))
    print("2/3 Training models and building recommendations")
    for version, b in pipeline.build_all().items():
        print(f"  {version}: medium risk from {b.medium_cut:.0%}, levels",
              b.students["level"].value_counts().to_dict())
    if "--fast" in sys.argv:
        print("3/3 Evaluation skipped (--fast)")
    else:
        print("3/3 Evaluating")
        evaluate.run_all()
    print("Done. Start the dashboard with:  python -m streamlit run app/dashboard.py")


if __name__ == "__main__":
    main()
