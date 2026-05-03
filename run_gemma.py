"""
VLM-TestBed: Gemma 4 E2B vs Reference Model (/infer) Comparison
Range: 82-108 (Ronnit)

Requirements:
    pip install ollama requests

Usage:
    python run_gemma.py
"""

import ollama
import requests
import os
import csv
import json

# ── CONFIG ───────────────────────────────────────────────────────────────────
IMAGE_FOLDER = "/Users/ronnitrana/Downloads/images"  # <- CHANGE THIS
INFER_URL    = "http://100.127.211.103:3003/infer"
START_INDEX  = 0
END_INDEX    = 14
MODEL        = "gemma4:e2b"
OUTPUT_CSV   = "gemma_comparison.csv"
OUTPUT_JSON  = "gemma_comparison.json"

# ── VALID CATEGORIES (from /services/ml/categories.json) ─────────────────────
VALID_CATEGORIES = [
    "Aluminium foil",
    "Battery",
    "Aluminium blister pack",
    "Carded blister pack",
    "Other plastic bottle",
    "Clear plastic bottle",
    "Glass bottle",
    "Plastic bottle cap",
    "Metal bottle cap",
    "Broken glass",
    "Food Can",
    "Aerosol",
    "Drink can",
    "Toilet tube",
    "Other carton",
    "Egg carton",
    "Drink carton",
    "Corrugated carton",
    "Meal carton",
    "Pizza box",
    "Paper cup",
    "Disposable plastic cup",
    "Foam cup",
    "Glass cup",
    "Other plastic cup",
    "Food waste",
    "Glass jar",
    "Plastic lid",
    "Metal lid",
    "Other plastic",
    "Magazine paper",
    "Tissues",
    "Wrapping paper",
    "Normal paper",
    "Paper bag",
    "Plastified paper bag",
    "Plastic film",
    "Six pack rings",
    "Garbage bag",
    "Other plastic wrapper",
    "Single-use carrier bag",
    "Polypropylene bag",
    "Crisp packet",
    "Spread tub",
    "Tupperware",
    "Disposable food container",
    "Foam food container",
    "Other plastic container",
    "Plastic glooves",
    "Plastic utensils",
    "Pop tab",
    "Rope & strings",
    "Scrap metal",
    "Shoe",
    "Squeezable tube",
    "Plastic straw",
    "Paper straw",
    "Styrofoam piece",
    "Unlabeled litter",
    "Cigarette"
]
# ─────────────────────────────────────────────────────────────────────────────

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def query_gemma(image_path: str) -> dict:
    """
    Send image to Gemma 4 E2B. Prompt embeds valid categories and forces JSON output.
    Returns {"category": str, "confidence": str, "reasoning": str} or error.
    """
    categories_str = ", ".join(VALID_CATEGORIES)
    prompt = f"""You are a waste classification assistant.

Look at this image and classify the object into exactly one of these categories:
{categories_str}

Respond ONLY with valid JSON in this exact format, nothing else:
{{
  "category": "<one of the valid categories>",
  "confidence": "<high|medium|low>",
  "reasoning": "<one sentence explanation>"
}}

Rules:
- category MUST be one of: {categories_str}
- Do not add any text outside the JSON
- Do not use markdown or code blocks"""

    try:
        response = ollama.chat(
            model=MODEL,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": [image_path]
            }]
        )
        raw = response["message"]["content"].strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        parsed = json.loads(raw)

        # Validate category
        if parsed.get("category") not in VALID_CATEGORIES:
            return {
                "category": "INVALID",
                "confidence": "N/A",
                "reasoning": f"Gemma 4 E2B returned invalid category: {parsed.get('category')}",
                "raw": raw
            }

        return parsed

    except json.JSONDecodeError:
        return {"category": "JSON_ERROR", "confidence": "N/A", "reasoning": raw, "raw": raw}
    except Exception as e:
        return {"category": "ERROR", "confidence": "N/A", "reasoning": str(e), "raw": ""}


def query_reference_model(image_path: str) -> dict:
    """
    Send image to /infer endpoint (binary multipart).
    Returns {"object": str, "bounding_box": list} or error.
    """
    try:
        with open(image_path, "rb") as f:
            response = requests.post(
                INFER_URL,
                files={"image": f},
                timeout=30
            )
        data = response.json()

        if data.get("success") and data.get("results"):
            top = data["results"][0]
            return {
                "object": top.get("object", "unknown"),
                "bounding_box": top.get("bounding_box", []),
                "num_detections": len(data["results"])
            }
        else:
            return {"object": "NO_DETECTION", "bounding_box": [], "num_detections": 0}

    except Exception as e:
        return {"object": f"ERROR: {e}", "bounding_box": [], "num_detections": 0}


def main():
    all_files = sorted(os.listdir(IMAGE_FOLDER))
    assigned_files = all_files[START_INDEX:END_INDEX + 1]

    print(f"Model   : {MODEL}")
    print(f"Range   : {START_INDEX}-{END_INDEX} ({len(assigned_files)} files)")
    print(f"Endpoint: {INFER_URL}")
    print(f"Output  : {OUTPUT_CSV} + {OUTPUT_JSON}\n")

    results = []

    for i, filename in enumerate(assigned_files):
        global_index = START_INDEX + i
        filepath = os.path.join(IMAGE_FOLDER, filename)
        ext = os.path.splitext(filename)[1].lower()

        print(f"[{global_index}] {filename}")

        if ext in VIDEO_EXTENSIONS:
            print("  -> Skipping (video)")
            results.append({
                "index": global_index,
                "filename": filename,
                "type": "video",
                "gemma_category": "SKIPPED",
                "gemma_confidence": "",
                "gemma_reasoning": "",
                "reference_object": "SKIPPED",
                "reference_detections": 0,
                "match": "N/A",
                "vetted_label": "",
                "notes": ""
            })
            continue

        if ext not in IMAGE_EXTENSIONS:
            print("  -> Skipping (unsupported)")
            continue

        # Query Gemma 4 E2B
        print("  -> Querying Gemma 4 E2B...", end=" ", flush=True)
        gemma = query_gemma(filepath)
        print(gemma.get("category"))

        # Query reference model
        print("  -> Querying /infer...", end=" ", flush=True)
        ref = query_reference_model(filepath)
        print(ref.get("object"))

        # Check if they match
        match = "Y" if gemma.get("category") == ref.get("object") else "N"

        results.append({
            "index": global_index,
            "filename": filename,
            "type": "image",
            "gemma_category": gemma.get("category", ""),
            "gemma_confidence": gemma.get("confidence", ""),
            "gemma_reasoning": gemma.get("reasoning", ""),
            "reference_object": ref.get("object", ""),
            "reference_detections": ref.get("num_detections", 0),
            "match": match,
            "vetted_label": "",   # fill in manually from vetting tool
            "notes": ""
        })
        print()

    # Save CSV
    with open(OUTPUT_CSV, "w", newline="") as f:
        fieldnames = [
            "index", "filename", "type",
            "gemma_category", "gemma_confidence", "gemma_reasoning",
            "reference_object", "reference_detections",
            "match", "vetted_label", "notes"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # Save JSON
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

    # Print summary
    images_tested = [r for r in results if r["type"] == "image"]
    matches = [r for r in images_tested if r["match"] == "Y"]
    errors  = [r for r in images_tested if "ERROR" in str(r["gemma_category"])]

    print("-" * 50)
    print(f"Total files    : {len(results)}")
    print(f"Images tested  : {len(images_tested)}")
    print(f"Gemma 4 E2B vs /infer matches: {len(matches)}/{len(images_tested)}")
    if images_tested:
        print(f"Agreement rate : {len(matches)/len(images_tested)*100:.1f}%")
    if errors:
        print(f"Errors         : {len(errors)}")
    print(f"\nSaved: {OUTPUT_CSV} and {OUTPUT_JSON}")
    print("Open the CSV and fill in 'vetted_label' from the vetting tool.")


if __name__ == "__main__":
    main()