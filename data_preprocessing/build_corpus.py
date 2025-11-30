import os
import json
import uuid
import pandas as pd

RAW_DATA_DIR = "data/raw/mimic-iv-ext-direct-1.0.0"
OUTPUT_PATH = "data/processed/documents.jsonl"

# -----------------------------------------
# Recursively extract ALL text from JSON
# -----------------------------------------
def extract_text_recursive(data, path=""):
    lines = []

    if isinstance(data, dict):
        for key, value in data.items():
            # Add key as heading (important for context)
            if isinstance(key, str) and key.strip():
                lines.append(str(key))

            # Recurse into value
            lines.extend(extract_text_recursive(value, path + "/" + key))

    elif isinstance(data, list):
        for item in data:
            lines.extend(extract_text_recursive(item, path))

    elif isinstance(data, str):
        if data.strip():
            lines.append(data.strip())

    return lines


# -----------------------------------------
# Load JSON-based decision tree files
# -----------------------------------------
def load_json_files(folder_path, source_name):
    records = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.endswith(".json"):
                file_path = os.path.join(root, file)

                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    try:
                        data = json.load(f)
                    except:
                        continue

                text_parts = extract_text_recursive(data)
                combined_text = "\n".join(text_parts)

                disease_name = os.path.basename(os.path.dirname(root))

                records.append({
                    "id": str(uuid.uuid4()),
                    "text": combined_text,
                    "source": source_name,
                    "disease": disease_name,
                    "path": file_path
                })
    return records


# -----------------------------------------
# Load flowchart JSONs (already simple)
# -----------------------------------------
def load_flowcharts(flowchart_folder):
    records = []
    for file in os.listdir(flowchart_folder):
        if file.endswith(".json"):
            file_path = os.path.join(flowchart_folder, file)
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            text_parts = extract_text_recursive(data)
            combined_text = "\n".join(text_parts)

            disease_name = file.replace(".json", "")

            records.append({
                "id": str(uuid.uuid4()),
                "text": combined_text,
                "source": "diagnosis_flowchart",
                "disease": disease_name,
                "path": file_path
            })

    return records


# -----------------------------------------
# MAIN PIPELINE
# -----------------------------------------
def main():
    print("📌 Building unified corpus...")

    finished_path = os.path.join(RAW_DATA_DIR, "Finished")
    samples_path = os.path.join(RAW_DATA_DIR, "samples")
    flowchart_path = os.path.join(RAW_DATA_DIR, "Diagnosis_flowchart")

    print("➡ Loading Finished (main dataset)...")
    finished_records = load_json_files(finished_path, "finished")

    print("➡ Loading Samples (sample dataset)...")
    samples_records = load_json_files(samples_path, "samples")

    print("➡ Loading Diagnosis Flowcharts...")
    flowchart_records = load_flowcharts(flowchart_path)

    all_records = finished_records + samples_records + flowchart_records

    print(f"✅ Total documents collected: {len(all_records)}")

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    df = pd.DataFrame(all_records)
    df.to_json(OUTPUT_PATH, orient="records", lines=True, force_ascii=False)

    print(f"🎉 Corpus built and saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
