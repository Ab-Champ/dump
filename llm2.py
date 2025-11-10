
import json
import os
import glob
import torch
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from langchain_core.output_parsers import JsonOutputParser

# --- 1. Define Directories ---
INTERMEDIATE_TEXT_DIR = "intermediate_text"
STRUCTURED_OUTPUT_DIR = "structured_outputs"

# Create output directory if it doesn't exist
os.makedirs(STRUCTURED_OUTPUT_DIR, exist_ok=True)

# --- 2. Disable problematic Flash Attention ---
# This prevents the 'DynamicCache' / 'seen_tokens' error
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

# --- 3. Load LLM ---
print("Loading model (microsoft/Phi-3-mini-128k-instruct)...")
llm = HuggingFacePipeline.from_model_id(
    model_id="microsoft/Phi-3-mini-128k-instruct",
    task='text-generation',
    # model_kwargs={
    #     "torch_dtype": "auto",       # Automatic precision
    #     "device_map": "auto",        # GPU/CPU auto mapping
    #     "trust_remote_code": True,   # Required by Phi-3
    #     "attn_implementation": "eager"  # Fixes DynamicCache errors
    # },
    # pipeline_kwargs={
    #     "max_new_tokens": 4096,      # Long-context support
    #     "do_sample": True,           # Enables temperature control
    #     "temperature": 0.1           # Factual & stable generation
    # },
)
print("Model loaded successfully.")

# --- 4. Define Prompt and Parser ---
parser = JsonOutputParser()

prompt = PromptTemplate(
    template="""
You are a professional data extractor AI. Your task is to extract all structured data from the following PDF text.

The text may contain both tabular and non-tabular data.
You MUST respond with a single JSON object containing "tables" and "non_tabular_summary".

1. Tables:
- Identify all tables. Capture the headers and all rows.
- Return them under the "tables" key as a list of objects.
- Example format:
  "tables": [
    {{
      "table_id": "table_1",
      "columns": ["Header 1", "Header 2"],
      "rows": [
        {{"row_id": 1, "Header 1": "value", "Header 2": "value"}},
        {{"row_id": 2, "Header 1": "value", "Header 2": "value"}}
      ]
    }}
  ]

2. Non-tabular data:
"non_tabular_summary": A concise summary of all non-tabular data.

PDF text to analyze:
{content}

Guidelines:
- Include both "tables" and "non_tabular_summary", even if they are empty.
- Your entire response must be ONLY the JSON object, starting with {{ and ending with }}.
- Do not add any preamble, explanations, or markdown tags.

{format_instruction}
""",
    input_variables=["content"],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)

# --- 5. Define Extraction Chain ---
extract_chain = prompt | llm | parser

# --- 6. Main Processing Loop ---
intermediate_files = glob.glob(os.path.join(INTERMEDIATE_TEXT_DIR, "*.json"))
print(f"\nFound {len(intermediate_files)} intermediate JSON files to process.")

if not intermediate_files:
    print(f"Error: No JSON files found in '{INTERMEDIATE_TEXT_DIR}'.")
    print("Please run the Phase 1/2 (PyMuPDF) script first.")

for json_path in intermediate_files:
    pdf_filename = os.path.basename(json_path)
    output_path = os.path.join(STRUCTURED_OUTPUT_DIR, pdf_filename)

    if os.path.exists(output_path):
        print(f"[*] Skipping {pdf_filename} (already processed)")
        continue

    print(f"[+] Processing {pdf_filename}...")
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            pdf_data = json.load(f)

        content_list = [page.get("text", "") for page in pdf_data.get("pages", [])]
        content = "\n\n--- Page Break ---\n\n".join(content_list)

        if not content.strip():
            print(f"[-] No text content in {pdf_filename}, saving empty structure.")
            result = {"tables": [], "non_tabular_summary": ""}
        else:
            result = extract_chain.invoke({"content": content})

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)
        print(f"[+] Saved structured output for {pdf_filename}")

    except Exception as e:
        print(f"[!] FAILED to process {pdf_filename}: {e}")
        error_info = {"error": str(e)}
        with open(output_path + ".error", "w", encoding="utf-8") as f:
            json.dump(error_info, f, indent=4)

print("\n--- All Processing Complete ---")
print(f"Structured JSON files saved to: {STRUCTURED_OUTPUT_DIR}")
print(f"You can now run the Phase 5 aggregation script.")
