import os
import json
from verifier_utils import load_json, build_oem_index, get_best_match, save_json

OEM_RAW = "outputs/oem_markings.json"
OEM_CLEAN = "outputs/oem_markings_clean.json"
OCR_PATH = "outputs/ocr_results.json"
OUT_PATH = "outputs/verification_results.json"

# thresholds
GENUINE_THRESH = 75    # >= -> GENUINE
SUSPECT_THRESH = 60    # 60-74 -> SUSPECT
# < 60 -> FAKE / UNKNOWN

def verify_markings(oem_raw_path=OEM_RAW, ocr_path=OCR_PATH):
    # Load or build cleaned OEM index
    if not os.path.exists(OEM_CLEAN):
        print("[*] Building cleaned OEM index...")
        oem_index = build_oem_index(oem_raw_path, out_clean_path=OEM_CLEAN)
    else:
        oem_index = load_json(OEM_CLEAN)

    ocr_results = load_json(ocr_path)
    final = {}
    for img_name, ocr_text in ocr_results.items():
        ic, token, score, method = get_best_match(ocr_text, oem_index)

        if score >= GENUINE_THRESH:
            label = "GENUINE"
        elif score >= SUSPECT_THRESH:
            label = "SUSPECT (REVIEW)"
        else:
            label = "FAKE / UNKNOWN"

        final[img_name] = {
            "ocr_text": ocr_text,
            "matched_ic": ic,
            "matched_token": token,
            "score": int(score),
            "method": method,
            "result": label
        }

    save_json(final, OUT_PATH)
    print(json.dumps(final, indent=4))
    return final

if __name__ == "__main__":
    verify_markings()
