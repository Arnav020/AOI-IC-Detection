import os
import re
import json
from PyPDF2 import PdfReader

def extract_text_from_pdf(pdf_path, max_pages=5):
    """Extract text from the first `max_pages` of a PDF for efficiency."""
    reader = PdfReader(pdf_path)
    text = ""
    num_pages = min(len(reader.pages), max_pages)
    for i in range(num_pages):
        page_text = reader.pages[i].extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def looks_like_part_number(token: str) -> bool:
    """Decide if a token looks like a real IC part number, not internal register names."""
    token = token.upper()

    # Reject common register/bit names
    if re.match(r'^(PCINT|OCR|TCNT|TCCR|WGM|ADMUX|ADCSRA|DDRA|PORT|PIN)[0-9]*$', token):
        return False

    # Known IC prefixes / vendors
    prefixes = (
        "AT", "ATMEGA", "ATTINY", "SN", "LM", "TL", "NE", "CD", "MC", "MCP",
        "PIC", "ULN", "IRF", "OPA", "AD", "MAX", "DS", "74"
    )
    if any(token.startswith(p) for p in prefixes):
        return True

    # Must contain letters + digits and at least 5 characters
    if any(c.isdigit() for c in token) and any(c.isalpha() for c in token) and len(token) >= 5:
        return True

    return False

def extract_possible_markings(text):
    """
    Extract probable IC part markings / package codes from datasheet text.
    Stricter filtering to reduce noise from IC family mentions.
    """
    text = text.upper()
    
    # Regex patterns for IC markings
    patterns = [
        r'\b[A-Z]{2,}[0-9]{2,}[A-Z0-9\-]*\b',  # stricter general letter+digit combos
        r'ATMEGA[0-9A-Z\-]+',
        r'NE555[A-Z\-]*',
        r'LM[0-9A-Z\-]+',
        r'TL0[0-9A-Z\-]+',
        r'SN74[A-Z0-9\-]+'
    ]

    matches = []
    for p in patterns:
        matches += re.findall(p, text)

    # Remove common false positives
    blacklist = {
        "PAGE","TABLE","PIN","TOP","VIEW","DATASHEET","RESET","ORG",
        "CODE","REVISED","JANUARY","FEBRUARY","MARCH","APRIL","MAY","JUNE",
        "JULY","AUGUST","SEPTEMBER","OCTOBER","NOVEMBER","DECEMBER",
        "MAXIMUM","MINIMUM","TYPICAL","VALUE","TEMPERATURE"
    }

    filtered = [m for m in matches if m not in blacklist and looks_like_part_number(m)]

    # Count frequency and take top unique markings
    freq = {}
    for m in filtered:
        freq[m] = freq.get(m, 0) + 1

    # Prioritize markings that appear early and frequently
    top_markings = sorted(freq.items(), key=lambda x: (-x[1], len(x[0])))[:15]
    return [m[0] for m in top_markings]

def parse_all_datasheets(folder="datasheets"):
    results = {}
    for file in os.listdir(folder):
        if file.lower().endswith(".pdf"):
            path = os.path.join(folder, file)
            print(f"[*] Parsing {file}...")
            text = extract_text_from_pdf(path)
            markings = extract_possible_markings(text)
            results[file.replace(".pdf", "")] = markings
    return results

if __name__ == "__main__":
    data = parse_all_datasheets()
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/oem_markings.json", "w") as f:
        json.dump(data, f, indent=4)
    print(json.dumps(data, indent=4))
