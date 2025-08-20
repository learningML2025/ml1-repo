import pytesseract
from PIL import Image
import re
import os
import pandas as pd

# --- KONFIGURATION ---
# WICHTIG: Passe diesen Pfad an den Installationsort von Tesseract an!
# Für Windows:
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
# Für macOS/Linux (Beispielpfad, kann variieren):
# pytesseract.pytesseract.tesseract_cmd = r'/usr/local/bin/tesseract'

# Das Verzeichnis, in dem deine Rechnungsbilder liegen
INPUT_DIRECTORY = 'C:\\Deine\\Rechnungen\\Input'  # Passe diesen Pfad an!

# Die Ausgabedatei für die extrahierten Daten
OUTPUT_CSV_FILE = 'C:\\Deine\\Rechnungen\\Output\\rechnungsdaten.csv'  # Passe diesen Pfad an!


# Stelle sicher, dass das Output-Verzeichnis existiert, z.B. C:\Deine\Rechnungen\Output

# --- FUNKTION ZUR DATENEXTRAKTION ---
def extract_invoice_data(image_path):
    """
    Extrahiert Text aus einem Rechnungsbild und versucht, spezifische Daten
    (Rechnungsnummer, Datum, Gesamtbetrag, MwSt.) mit Regex zu finden.
    """
    try:
        # Öffne das Bild und führe OCR aus (Sprache auf Deutsch setzen)
        # 'deu' steht für Deutsch. Du kannst auch 'eng' für Englisch oder 'deu+eng' für beide nutzen.
        text = pytesseract.image_to_string(Image.open(image_path), lang='deu')

        # Initialisiere ein Dictionary für die extrahierten Daten
        data = {
            'Dateiname': os.path.basename(image_path),
            'Rechnungsnummer': None,
            'Datum': None,
            'Gesamtbetrag': None,
            'MwSt_Betrag': None,
            'Roh_Text_Auszug': text[:500].replace('\n', ' ')  # Erster Teil des Rohtextes zur Überprüfung
        }

        # --- REGEX-MUSTER FÜR DIE EXTRAKTION ---
        # Diese Muster sind Beispiele und müssen möglicherweise an deine spezifischen Rechnungen angepasst werden!
        # Rechnungsnummer: Sucht nach "Rechnungsnummer", "Rechnungs-Nr", "Invoice No" gefolgt von Zahlen/Buchstaben
        match_inv_num = re.search(
            r'(?:Rechnungsnummer|Rechnungs-Nr\.?|Invoice No\.?|Beleg-Nr\.?)\s*[:#]?\s*([A-Za-z0-9\-/]+)', text,
            re.IGNORECASE)
        if match_inv_num:
            data['Rechnungsnummer'] = match_inv_num.group(1).strip()

        # Datum: Sucht nach "Datum", "Date" gefolgt von einem Datumsformat (TT.MM.JJJJ oder JJJJ-MM-TT)
        match_date = re.search(r'(?:Datum|Date):\s*(\d{1,2}\.\d{1,2}\.\d{4}|\d{4}-\d{1,2}-\d{1,2})', text,
                               re.IGNORECASE)
        if match_date:
            data['Datum'] = match_date.group(1).strip()
        else:  # Versuch, ein Datum ohne explizites Label zu finden (oft am Anfang/Ende)
            match_date_standalone = re.search(r'(\d{1,2}\.\d{1,2}\.\d{4})', text)
            if match_date_standalone:
                data['Datum'] = match_date_standalone.group(1).strip()

        # Gesamtbetrag: Sucht nach "Gesamtbetrag", "Total", "Summe" gefolgt von einer Zahl (mit Komma oder Punkt)
        # Sucht auch nach Beträgen, die mit Währungssymbolen beginnen oder enden
        match_total = re.search(r'(?:Gesamtbetrag|Total|Summe|Betrag)\s*(?:EUR|€|\$)?\s*([\d\.,]+)', text,
                                re.IGNORECASE)
        if match_total:
            # Ersetze Komma durch Punkt für konsistente numerische Umwandlung
            data['Gesamtbetrag'] = match_total.group(1).replace(',', '.').strip()
        else:  # Versuch, einen Betrag ohne explizites Label zu finden (oft am Ende der Rechnung)
            match_total_standalone = re.search(r'(\d{1,}\.\d{2}|\d{1,},\d{2})\s*(?:EUR|€|\$)', text)
            if match_total_standalone:
                data['Gesamtbetrag'] = match_total_standalone.group(1).replace(',', '.').strip()

        # MwSt.-Betrag: Sucht nach "MwSt", "USt", "VAT" gefolgt von einer Zahl
        match_vat = re.search(r'(?:MwSt|USt|VAT)\s*(?:EUR|€|\$)?\s*([\d\.,]+)', text, re.IGNORECASE)
        if match_vat:
            data['MwSt_Betrag'] = match_vat.group(1).replace(',', '.').strip()

        return data

    except Exception as e:
        print(f"Fehler beim Verarbeiten von {image_path}: {e}")
        return None


# --- HAUPTPROGRAMM ---
if __name__ == "__main__":
    extracted_records = []

    # Stelle sicher, dass das Output-Verzeichnis existiert
    output_dir = os.path.dirname(OUTPUT_CSV_FILE)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Iteriere durch alle Dateien im Eingabeverzeichnis
    for filename in os.listdir(INPUT_DIRECTORY):
        # Überprüfe, ob es sich um ein unterstütztes Bildformat handelt
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            file_path = os.path.join(INPUT_DIRECTORY, filename)
            print(f"Verarbeite: {file_path}")

            # Extrahiere Daten
            data = extract_invoice_data(file_path)
            if data:
                extracted_records.append(data)

    # Speichere die extrahierten Daten in einer CSV-Datei
    if extracted_records:
        df = pd.DataFrame(extracted_records)
        df.to_csv(OUTPUT_CSV_FILE, index=False, encoding='utf-8')
        print(f"\nExtraktion abgeschlossen. Daten gespeichert in: {OUTPUT_CSV_FILE}")
    else:
        print("\nKeine Daten extrahiert. Überprüfe das Eingabeverzeichnis und die Dateiformate.")
