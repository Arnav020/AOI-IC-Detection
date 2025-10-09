#  🔍  AOI IC Marking Detection

Automated Optical Inspection (AOI) system for **IC marking detection, OCR, and verification** using AI/ML.  
This project enables automated detection of IC chips, extraction of markings, and verification against OEM datasheets for authenticity.

---

##  🚀 Overview

The system performs three main tasks:

1. **IC Detection & Cropping:**  
   Detects ICs in an image and crops the region containing the markings for further processing.

2. **Optical Character Recognition (OCR):**  
   Uses **EasyOCR** to read textual markings on the cropped IC images. The OCR module converts IC markings into machine-readable strings.

3. **Verification against OEM Datasheets:**  
   - OEM datasheets are parsed into JSON using a datasheet parser.  
   - OCR results are compared with known IC markings using **substring matching** and **fuzzy matching** for accuracy.  
   - Provides a verification result such as `GENUINE` or `NOT MATCHED`.

---

##  🧠 Technical Concepts

- **Object Detection:**  
  A pre-trained AI model (YOLOv8 or similar) detects ICs in uploaded images. It outputs bounding boxes and confidence scores for each detected IC.

- **Image Cropping:**  
  Detected bounding boxes are used to crop the IC region into separate images. These crops are saved for OCR processing.

- **OCR (Optical Character Recognition):**  
  - EasyOCR reads text from the cropped IC images.  
  - Multiple detections per image are supported.  
  - Each detected IC marking is converted into a string for verification.

- **Datasheet Parsing & Verification:**  
  - PDF datasheets are converted into structured JSON data for easy comparison.  
  - OCR results are verified by checking for **exact substring matches** or using **fuzzy string matching** to handle minor OCR errors.  
  - A score and verification result are generated for each IC.

- **File Handling & Pipeline Management:**  
  - `test_images/` stores uploaded images.  
  - `crop/` stores cropped IC images for OCR.  
  - Both folders are cleared automatically for each run to ensure previous results do not interfere.  

- **AI/ML Concepts:**  
  - Object detection (bounding boxes and confidence scores).  
  - Text recognition via deep learning-based OCR.  
  - Fuzzy string matching for verification.  
  - Modular pipeline design for batch processing.

---

## Technologies Used

- **Python 3.12** – Core programming language.  
- **PyTorch** – For AI/ML model inference (IC detection).  
- **EasyOCR** – Text extraction from images.  
- **FastAPI** – API backend to accept image uploads and return results.  
- **Pathlib, Shutil** – File and folder management in Python.  
- **JSON** – Storing parsed OEM datasheet markings.  
- **YOLOv8 (or similar)** – For object detection on IC images.

---

## Workflow

1. User uploads IC images to the system.  
2. System clears previous `test_images/` and `crop/` directories.  
3. ICs in the images are detected and cropped.  
4. Cropped IC images are processed by OCR to extract markings.  
5. Extracted text is verified against pre-parsed OEM datasheets.  
6. Results are returned as structured JSON with OCR text and verification status.

---

## API Usage (Brief)

- **POST /infer:** Upload IC images for processing.  
- Returns a JSON with:
  - `ocr_results` – Text extracted from cropped IC images.  
  - `verification_results` – OEM verification results (`GENUINE`, `NOT MATCHED`).  

Frontend or web developers can integrate this endpoint into a website to send images and receive verified results dynamically.

---

## Notes

- The pipeline is designed to be **reusable** and **modular**.  
- Previous runs do not affect new inference results due to automatic clearing of `test_images/` and `crop/` folders.  
- OEM datasheet JSON is generated once and reused for all inferences for faster performance.  

---

## License

MIT License © 2025 Arnav Joshi
