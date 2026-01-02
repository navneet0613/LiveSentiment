# utils.py
import re

def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"http\S+|www\.\S+", "", t)
    t = re.sub(r"@\w+|#\w+", "", t)
    t = re.sub(r"[^a-z\s:)(]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t
