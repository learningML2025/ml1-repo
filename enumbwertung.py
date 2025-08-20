import pandas as pd
from enum import Enum
import numpy as np

# Enum für Bewertungskategorien definieren
class Bewertung(Enum):
    SEHR_SCHLECHT = 1
    SCHLECHT = 2
    MITTELMÄSSIG = 3
    GUT = 4
    SEHR_GUT = 5

# Enum für Produktkategorien
class Produktkategorie(Enum):
    ELEKTRONIK = "Elektronik"
    KLEIDUNG = "Kleidung"
    BÜCHER = "Bücher"
    HAUSHALT = "Haushalt"
    SPORT = "Sport"

# Beispieldaten erstellen
np.random.seed(42)
daten = {
    'kunde_id': range(1, 101),
    'produkt': np.random.choice(['Laptop', 'Smartphone', 'T-Shirt', 'Jeans', 
                                'Roman', 'Kochbuch', 'Mixer', 'Staubsauger',
                                'Laufschuhe', 'Fußball'], 100),
    'kategorie': np.random.choice([k.value for k in Produktkategorie], 100),
    'bewertung': np.random.choice([b.value for b in Bewertung], 100),
    'preis': np.random.uniform(10, 500, 100).round(2)
}

# DataFrame erstellen
df = pd.DataFrame(daten)

# Kategorische Daten mit Enum-Werten erstellen
df['kategorie_cat'] = pd.Categorical(df['kategorie'], categories=[k.value for k in Produktkategorie])
df['bewertung_cat'] = pd.Categorical(df['bewertung'], categories=[b.value for b in Bewertung], ordered=True)

print("=== KUNDENBEWERTUNGEN ANALYSE ===\n")
print("Ersten 10 Datensätze:")
print(df.head(10))
print("\n" + "="*50)

# Funktionen für Enum-basierte Analysen
def bewertung_zu_text(wert):
    """Konvertiert numerische Bewertung zu Text"""
    for b in Bewertung:
        if b.value == wert:
            return b.name.replace('_', ' ').title()
    return "Unbekannt"

def kategorie_statistiken(dataframe):
    """Zeigt Statistiken pro Produktkategorie"""
    print("\n=== STATISTIKEN PRO KATEGORIE ===")
    for kategorie in Produktkategorie:
        kategorie_daten = dataframe[dataframe['kategorie'] == kategorie.value]
        if len(kategorie_daten) > 0:
            avg_bewertung = kategorie_daten['bewertung'].mean()
            avg_preis = kategorie_daten['preis'].mean()
            anzahl = len(kategorie_daten)
            
            print(f"\n{kategorie.value}:")
            print(f"  Anzahl Bewertungen: {anzahl}")
            print(f"  Durchschnittliche Bewertung: {avg_bewertung:.2f} ({bewertung_zu_text(round(avg_bewertung))})")
            print(f"  Durchschnittlicher Preis: €{avg_preis:.2f}")

def bewertungsverteilung():
    """Zeigt die Verteilung der Bewertungen"""
    print("\n=== BEWERTUNGSVERTEILUNG ===")
    bewertung_counts = df['bewertung'].value_counts().sort_index()
    
    for bewertung_wert in sorted(bewertung_counts.index):
        anzahl = bewertung_counts[bewertung_wert]
        prozent = (anzahl / len(df)) * 100
        text = bewertung_zu_text(bewertung_wert)
        sterne = "★" * bewertung_wert + "☆" * (5 - bewertung_wert)
        print(f"{sterne} {text}: {anzahl} ({prozent:.1f}%)")

def beste_produkte_pro_kategorie():
    """Findet die besten Produkte pro Kategorie"""
    print("\n=== BESTE PRODUKTE PRO KATEGORIE ===")
    
    for kategorie in Produktkategorie:
        kategorie_daten = df[df['kategorie'] == kategorie.value]
        if len(kategorie_daten) > 0:
            # Gruppierung nach Produkt und Berechnung der durchschnittlichen Bewertung
            produkt_bewertungen = kategorie_daten.groupby('produkt')['bewertung'].agg(['mean', 'count'])
            # Nur Produkte mit mindestens 2 Bewertungen
            produkt_bewertungen = produkt_bewertungen[produkt_bewertungen['count'] >= 2]
            
            if len(produkt_bewertungen) > 0:
                bestes_produkt = produkt_bewertungen['mean'].idxmax()
                beste_bewertung = produkt_bewertungen.loc[bestes_produkt, 'mean']
                anzahl_bewertungen = produkt_bewertungen.loc[bestes_produkt, 'count']
                
                print(f"\n{kategorie.value}:")
                print(f"  Bestes Produkt: {bestes_produkt}")
                print(f"  Durchschnittsbewertung: {beste_bewertung:.2f} ({bewertung_zu_text(round(beste_bewertung))})")
                print(f"  Anzahl Bewertungen: {int(anzahl_bewertungen)}")

def preis_bewertung_korrelation():
    """Analysiert die Korrelation zwischen Preis und Bewertung"""
    print("\n=== PREIS-BEWERTUNG ANALYSE ===")
    korrelation = df['preis'].corr(df['bewertung'])
    print(f"Korrelation zwischen Preis und Bewertung: {korrelation:.3f}")
    
    if korrelation > 0.1:
        print("→ Teurere Produkte tendieren zu besseren Bewertungen")
    elif korrelation < -0.1:
        print("→ Teurere Produkte tendieren zu schlechteren Bewertungen")
    else:
        print("→ Kein starker Zusammenhang zwischen Preis und Bewertung")
    
    # Preisbereiche analysieren
    df['preis_bereich'] = pd.cut(df['preis'], 
                                bins=[0, 50, 100, 200, 500], 
                                labels=['€0-50', '€50-100', '€100-200', '€200+'])
    
    print("\nDurchschnittliche Bewertung pro Preisbereich:")
    preis_bewertung = df.groupby('preis_bereich')['bewertung'].agg(['mean', 'count'])
    for bereich in preis_bewertung.index:
        if pd.notna(bereich):
            avg = preis_bewertung.loc[bereich, 'mean']
            count = preis_bewertung.loc[bereich, 'count']
            print(f"  {bereich}: {avg:.2f} ({bewertung_zu_text(round(avg))}) - {int(count)} Produkte")

# Analysen ausführen
kategorie_statistiken(df)
bewertungsverteilung()
beste_produkte_pro_kategorie()
preis_bewertung_korrelation()

print("\n" + "="*50)
print("=== ENUM VORTEILE IN DIESER ANWENDUNG ===")
print("✓ Typsicherheit: Nur gültige Bewertungen/Kategorien möglich")
print("✓ Lesbarkeit: Enum-Namen sind selbsterklärend")
print("✓ Wartbarkeit: Zentrale Definition aller Kategorien")
print("✓ IDE-Unterstützung: Autocomplete für Enum-Werte")
print("✓ Refactoring: Änderungen an einem Ort wirken überall")