from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

def test_dataset_contains_29_text_files():
    files = list(RAW.glob("*.txt"))
    assert len(files) == 29

def test_filenames_are_numeric_txt_files():
    files = list(RAW.glob("*.txt"))
    assert all(p.stem.isdigit() for p in files)
