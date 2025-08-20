import pytesseract
from PIL import Image
import re
import os

# Set the path to the Tesseract executable (change if necessary)
# pytesseract.pytesseract.tesseract_cmd = r'/usr/local/bin/tesseract' # For macOS/Linux
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe' # For Windows

input_directory = '/Users/hung/Desktop/ki/pandas_training/doc'
output_file = 'C:\\Rechnungen_Output\\extracted_data.csv' # Where to save results

def extract_invoice_data(image_path):
    try:
        # Perform OCR
        text = pytesseract.image_to_string(Image.open(image_path), lang='deu') # 'deu' for German

        data = {
            'file_name': os.path.basename(image_path),
            'invoice_number': None,
            'date': None,
            'total_amount': None,
            'vat_amount': None
        }

        # --- Regex Patterns for Extraction (These will need careful tuning!) ---
        # Example for Invoice Number (very basic, needs refinement)
        match_inv_num = re.search(r'(?:Rechnungsnummer|Rechnungs-Nr\.|Invoice No\.)\s*[:#]?\s*([A-Za-z0-9\-/]+)', text, re.IGNORECASE)
        if match_inv_num:
            data['invoice_number'] = match_inv_num.group(1).strip()

        # Example for Date (adjust format as needed)
        match_date = re.search(r'(?:Datum|Date):\s*(\d{1,2}\.\d{1,2}\.\d{4})', text, re.IGNORECASE)
        if match_date:
            data['date'] = match_date.group(1).strip()

        # Example for Total Amount (handles decimal comma/dot)
        match_total = re.search(r'(?:Gesamtbetrag|Total|Summe)\s*(?:EUR|€)?\s*([\d\.,]+)', text, re.IGNORECASE)
        if match_total:
            # Replace comma with dot for consistent numerical conversion
            data['total_amount'] = match_total.group(1).replace(',', '.').strip()

        # Example for VAT Amount
        match_vat = re.search(r'(?:MwSt|USt|VAT)\s*([\d\.,]+)', text, re.IGNORECASE)
        if match_vat:
            data['vat_amount'] = match_vat.group(1).replace(',', '.').strip()

        return data

    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

if __name__ == "__main__":
    extracted_records = []
    for filename in os.listdir(input_directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.pdf')): # Basic image/pdf check
            file_path = os.path.join(input_directory, filename)
            print(f"Processing: {file_path}")
            data = extract_invoice_data(file_path)
            if data:
                extracted_records.append(data)

    # Save to CSV (basic example)
    import pandas as pd
    if extracted_records:
        df = pd.DataFrame(extracted_records)
        df.to_csv(output_file, index=False)
        print(f"Extracted data saved to {output_file}")
    else:
        print("No data extracted.")
