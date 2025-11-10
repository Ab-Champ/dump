import fitz  # This is PyMuPDF
import os
import json

# Define where to save intermediate and final files
EXTRACTION_DIR = "extracted_pdfs"
TEXT_JSON_DIR = "intermediate_text"
os.makedirs(EXTRACTION_DIR, exist_ok=True)
os.makedirs(TEXT_JSON_DIR, exist_ok=True)

def process_pdf(pdf_path, parent_name="null"):
    """
    Recursively extracts text, data, and embedded PDFs.
    Saves text content to an intermediate JSON file.
    Returns a dictionary node representing this PDF and its children.
    """
    
    # --- Step 1: Initialize info for this PDF ---
    pdf_filename = os.path.basename(pdf_path)
    current_node = {
        "pdf_name": pdf_filename,
        "parent": parent_name,
        "path": pdf_path,
        "intermediate_json": "", # We'll fill this in
        "children": [] # List to hold child nodes
    }

    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        print(f"Error opening {pdf_path}: {e}")
        return None # Skip this file

    # --- Step 2: Extract Text (Your Storage Structure) ---
    pages_data = []
    for i, page in enumerate(doc):
        pages_data.append({
            "page_number": i + 1,
            "text": page.get_text()
        })
    
    # Create the intermediate JSON file (Your Step 2)
    intermediate_data = {
        "pdf_name": pdf_filename,
        "parent": parent_name,
        "path": pdf_path,
        "pages": pages_data
    }
    
    # Save the intermediate JSON
    json_filename = pdf_filename.rsplit('.', 1)[0] + ".json"
    json_path = os.path.join(TEXT_JSON_DIR, json_filename)
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(intermediate_data, f, indent=2)
    current_node["intermediate_json"] = json_path

    # --- Step 1 (Cont.): Find and Extract Embedded PDFs ---
    
    # --- FIX IS HERE (Add '()' to call the method) ---
    if doc.embfile_count() > 0:
        print(f"Found {doc.embfile_count()} embedded files in {pdf_filename}")
        
        for i in range(doc.embfile_count()):
            # --- END FIX ---
            
            info = doc.embfile_info(i)
            filename = info.get("filename", f"embedded_{i}")
            
            # Ensure it's a PDF before processing
            if filename.lower().endswith(".pdf"):
                try:
                    # Get the file content
                    buffer = doc.embfile_get(i)
                    
                    # Save the embedded PDF to disk
                    child_path = os.path.join(EXTRACTION_DIR, filename)
                    with open(child_path, 'wb') as f:
                        f.write(buffer)
                    
                    # --- Step 1 (Cont.): RECURSE ---
                    print(f"Recursively processing {filename}...")
                    child_node = process_pdf(child_path, parent_name=pdf_filename)
                    if child_node:
                        current_node["children"].append(child_node)
                        
                except Exception as e:
                    print(f"Error extracting/processing embedded file {filename}: {e}")

    doc.close()
    return current_node

# --- To start the whole process ---
print("Starting extraction...")
# IMPORTANT: Use your actual main PDF path here
MAIN_PDF_PATH = "input/main.pdf" 

if not os.path.exists(MAIN_PDF_PATH):
    print(f"Error: Main PDF file not found at {MAIN_PDF_PATH}")
else:
    # process_pdf returns a tree structure of all processed files
    hierarchy_tree = process_pdf(MAIN_PDF_PATH)

    # Save the complete hierarchy map.
    if hierarchy_tree:
        with open("file_hierarchy.json", 'w') as f:
            json.dump(hierarchy_tree, f, indent=2)

        print("Extraction and intermediate JSON creation complete.")
        print(f"Hierarchy map saved to file_hierarchy.json")
    else:
        print("No hierarchy was generated. Check for errors.")