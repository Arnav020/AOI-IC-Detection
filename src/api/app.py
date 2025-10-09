# src/api/app.py
import os
import shutil
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pathlib import Path
import json

from ..pipeline import run_pipeline
from ..data_preparation import pdf_parser

# Initialize FastAPI app
app = FastAPI(
    title="AOI IC Marking Detection API",
    description="Upload IC images and get OCR + verification results.",
    version="1.0.0"
)

# Set folders
UPLOAD_FOLDER = Path("uploads")
TEST_IMAGES_FOLDER = Path("test_images")  # pipeline expects this
CROPS_FOLDER = Path("outputs/crops")  # folder where pipeline saves crops
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
TEST_IMAGES_FOLDER.mkdir(parents=True, exist_ok=True)
CROPS_FOLDER.mkdir(parents=True, exist_ok=True)

# Preload or generate OEM markings JSON
OEM_JSON_PATH = Path("outputs/oem_markings.json")
DATASHEETS_FOLDER = Path("datasheets")

if not OEM_JSON_PATH.exists():
    print("[*] OEM markings JSON not found, parsing datasheets...")
    markings_data = pdf_parser.parse_all_datasheets(folder=DATASHEETS_FOLDER)
    os.makedirs("outputs", exist_ok=True)
    with open(OEM_JSON_PATH, "w") as f:
        json.dump(markings_data, f, indent=4)
    print("[*] OEM markings JSON generated.")
else:
    with open(OEM_JSON_PATH) as f:
        markings_data = json.load(f)
    print("[*] Loaded OEM markings JSON.")

# Endpoint to check API is alive
@app.get("/")
def root():
    return {"status": "API is running", "version": "1.0.0"}

# Endpoint to upload IC images and run the pipeline
@app.post("/infer")
async def infer_ic(images: list[UploadFile] = File(...)):
    # Clear previous test_images folder
    if TEST_IMAGES_FOLDER.exists():
        shutil.rmtree(TEST_IMAGES_FOLDER)
    TEST_IMAGES_FOLDER.mkdir(parents=True, exist_ok=True)

    # Clear previous crops folder completely
    if CROPS_FOLDER.exists():
        shutil.rmtree(CROPS_FOLDER)
    CROPS_FOLDER.mkdir(parents=True, exist_ok=True)

    # Save uploaded images
    for img_file in images:
        img_path = TEST_IMAGES_FOLDER / img_file.filename
        with open(img_path, "wb") as f:
            shutil.copyfileobj(img_file.file, f)
        await img_file.close()  # close to avoid Windows file locks

    # Run your existing pipeline
    ocr_results, verification_results = run_pipeline(input_folder=str(TEST_IMAGES_FOLDER))

    # Combine results
    combined = {
        "ocr_results": ocr_results,
        "verification_results": verification_results
    }

    return JSONResponse(content=combined)
