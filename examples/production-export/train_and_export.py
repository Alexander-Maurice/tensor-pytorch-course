from pathlib import Path

from modeling import export_model

if __name__ == "__main__":
    Path("artifacts").mkdir(exist_ok=True)
    print("Final train loss:", export_model())
