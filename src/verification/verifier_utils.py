import re
import json
import os
from fuzzywuzzy import fuzz

# --- utility helpers -------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)

def normalize_token(s):
    """Uppercase and remove spaces and strange punctuation."""
    if not s: 
        return ""
    s = s.upper()
    s = re.sub(r'[^A-Z0-9\-]', '', s)   # keep letters, digits, hyphen
    s = s.strip('-')
    return s

def likely_part_token(s):
    """
    Heuristics to decide if a token looks like a real part marking.
    Rejects registers and months.
    """
    if not s:
        return False
    s = s.upper()
    blacklist = {
        "REVISED","JANUARY","FEBRUARY","MARCH","APRIL","MAY","JUNE",
        "JULY","AUGUST","SEPTEMBER","OCTOBER","NOVEMBER","DECEMBER",
        "PAGE","TABLE","TOP","VIEW","DATASHEET","LIMITED","LARGE","NIPDAU",
        "PEAK","REFLOW","PRODUCTION","ACTIVE","OP","TEMP","PACKAGE","PIN","FUNCTIONS"
    }
    if any(b in s for b in blacklist) or len(s) < 3:
        return False
    has_digit = any(c.isdigit() for c in s)
    has_alpha = any(c.isalpha() for c in s)
    prefixes = ("ATMEGA","SN","LM","TL","NE","CD","PIC","MCP","74","SN74","ULN")
    return (has_digit and has_alpha) or any(s.startswith(p) for p in prefixes) or len(s) >= 4

# --- OEM DB cleaning -------------------------------------------------------

def build_oem_index(oem_json_path, out_clean_path="outputs/oem_markings_clean.json"):
    """
    Load raw OEM markings output and produce a cleaned dict:
    { ic_name: [normalized tokens...] }
    Includes canonical token from the ic filename/key.
    """
    raw = load_json(oem_json_path)
    cleaned = {}
    for ic_name, tokens in raw.items():
        ic_key_token = normalize_token(ic_name)
        candidate_set = set()
        if likely_part_token(ic_key_token):
            candidate_set.add(ic_key_token)
        for t in tokens:
            nt = normalize_token(t)
            if likely_part_token(nt):
                candidate_set.add(nt)
        cleaned[ic_name] = sorted(candidate_set)
    save_json(cleaned, out_clean_path)
    return cleaned

# --- OCR <-> OEM matching -------------------------------------------------

def extract_candidate_substrings(ocr_text):
    """
    Extract candidate substrings from OCR string.
    """
    if not ocr_text:
        return []
    s = ocr_text.upper()
    candidates = set(re.findall(r'[A-Z]{2,}\d{1,}[A-Z0-9\-]*', s))
    candidates |= set(re.findall(r'[A-Z]{3,}', s))
    return [normalize_token(x) for x in candidates if x]

def score_pair(ocr_norm, token):
    """
    Score an OCR-normalized string vs an OEM token.
    """
    if not ocr_norm or not token:
        return 0
    if token in ocr_norm:
        return 100
    if ocr_norm in token:
        return 95
    return fuzz.partial_ratio(ocr_norm, token)

def get_best_match(ocr_text, oem_index):
    """
    Given OCR text and OEM index, return best_ic, best_token, score, method
    """
    ocr_norm = normalize_token(ocr_text)
    ocr_candidates = extract_candidate_substrings(ocr_text)
    best = {"ic": None, "token": None, "score": 0, "method": None}

    # 1️⃣ Substring match preferred
    for ic, tokens in oem_index.items():
        for t in tokens:
            if t in ocr_norm or any(t in c for c in ocr_candidates):
                return ic, t, 100, "substring"

    # 2️⃣ Fuzzy match fallback
    for ic, tokens in oem_index.items():
        for t in tokens:
            s = score_pair(ocr_norm, t)
            if s > best["score"]:
                best.update({"ic": ic, "token": t, "score": s, "method": "fuzzy"})
    return best["ic"], best["token"], best["score"], best["method"]
