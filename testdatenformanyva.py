import pandas as pd
import numpy as np
import random

def generate_test_data(num_samples=100):
    """
    Generiert realistische Testdaten für die Kreditklassifizierung
    """
    np.random.seed(42)  # Für reproduzierbare Ergebnisse
    random.seed(42)
    
    # Listen für kategorische Werte
    familienstaende = ['Verheiratet', 'Ledig', 'Witwe']
    risikofaktoren = ['Nichtraucher', 'Raucher', 'Schnelles Auto', 'Raucher + Schnelles Auto']
    
    # Gewichtungen für realistischere Verteilungen
    familienstand_weights = [0.45, 0.5, 0.05]  # Verheiratet, Ledig, Witwe
    risiko_weights = [0.5, 0.25, 0.15, 0.1]    # Nichtraucher, Raucher, Auto, Beides
    
    data = []
    
    for i in range(num_samples):
        # Basis-demografische Daten
        alter = np.random.randint(18, 70)
        
        # Einkommen basierend auf Alter (realistischer)
        if alter < 25:
            einkommen = np.random.randint(18000, 35000)
        elif alter < 35:
            einkommen = np.random.randint(25000, 55000)
        elif alter < 50:
            einkommen = np.random.randint(35000, 80000)
        else:
            einkommen = np.random.randint(30000, 90000)
        
        # Beschäftigungsjahre basierend auf Alter
        max_beschaeftigung = min(alter - 18, 35)
        beschaeftigung_jahre = round(np.random.uniform(0.2, max_beschaeftigung), 1)
        
        # Schulden korreliert mit Einkommen und Alter
        schulden_faktor = np.random.uniform(0.1, 0.8)
        schulden = int(einkommen * schulden_faktor * np.random.uniform(0.2, 1.2))
        schulden = max(0, min(schulden, 50000))  # Begrenzen auf 0-50k
        
        # Kategorische Merkmale
        familienstand = np.random.choice(familienstaende, p=familienstand_weights)
        risikofaktor = np.random.choice(risikofaktoren, p=risiko_weights)
        
        # Kreditklasse basierend auf Regeln bestimmen
        kredit_score = 0
        
        # Einkommen Score
        if einkommen >= 70000:
            kredit_score += 3
        elif einkommen >= 45000:
            kredit_score += 2
        elif einkommen >= 30000:
            kredit_score += 1
        else:
            kredit_score += 0
        
        # Alter Score
        if 30 <= alter <= 55:
            kredit_score += 2
        elif 25 <= alter <= 65:
            kredit_score += 1
        
        # Beschäftigung Score
        if beschaeftigung_jahre >= 10:
            kredit_score += 2
        elif beschaeftigung_jahre >= 3:
            kredit_score += 1
        
        # Schulden Score (negativ)
        schulden_ratio = schulden / einkommen if einkommen > 0 else 1
        if schulden_ratio <= 0.2:
            kredit_score += 2
        elif schulden_ratio <= 0.4:
            kredit_score += 1
        elif schulden_ratio <= 0.6:
            kredit_score += 0
        else:
            kredit_score -= 1
        
        # Familienstand Score
        if familienstand == 'Verheiratet':
            kredit_score += 1
        elif familienstand == 'Witwe':
            kredit_score += 0.5
        
        # Risikofaktor Score (negativ)
        if risikofaktor == 'Nichtraucher':
            kredit_score += 1
        elif risikofaktor == 'Raucher':
            kredit_score -= 0.5
        elif risikofaktor == 'Schnelles Auto':
            kredit_score -= 0.5
        elif risikofaktor == 'Raucher + Schnelles Auto':
            kredit_score -= 1
        
        # Zufälligkeit hinzufügen
        kredit_score += np.random.uniform(-1, 1)
        
        # Klasse basierend auf Score bestimmen
        if kredit_score >= 7:
            klasse = 'Genehmigt'
        elif kredit_score >= 4:
            klasse = 'Bedingt genehmigt'
        else:
            klasse = 'Abgelehnt'
        
        # Datenzeile hinzufügen
        data.append({
            'kunde_id': f'K{i+1:04d}',
            'einkommen': einkommen,
            'alter': alter,
            'beschaeftigung_jahre': beschaeftigung_jahre,
            'schulden': schulden,
            'familienstand': familienstand,
            'risikofaktoren': risikofaktor,
            'klasse': klasse
        })
    
    return pd.DataFrame(data)

def create_csv_files():
    """
    Erstellt verschiedene CSV-Dateien für Tests
    """
    
    # 1. Trainingsdaten (größerer Datensatz)
    print("Erstelle Trainingsdaten...")
    train_data = generate_test_data(500)
    train_data.to_csv('kreditdaten_training.csv', index=False, encoding='utf-8')
    print(f"✓ Training CSV erstellt: {len(train_data)} Datensätze")
    
    # 2. Testdaten (kleinerer Datensatz)
    print("Erstelle Testdaten...")
    test_data = generate_test_data(100)
    test_data.to_csv('kreditdaten_test.csv', index=False, encoding='utf-8')
    print(f"✓ Test CSV erstellt: {len(test_data)} Datensätze")
    
    # 3. Neue Anträge (ohne Klasse für Vorhersagen)
    print("Erstelle neue Anträge...")
    new_applications = generate_test_data(50)
    new_applications_without_class = new_applications.drop('klasse', axis=1)
    new_applications_without_class.to_csv('neue_kreditantraege.csv', index=False, encoding='utf-8')
    print(f"✓ Neue Anträge CSV erstellt: {len(new_applications_without_class)} Datensätze")
    
    # Statistiken anzeigen
    print("\n=== DATENSTATISTIKEN ===")
    
    print("\nTrainingsdaten Klassenverteilung:")
    print(train_data['klasse'].value_counts())
    print(f"Prozentual:")
    print(train_data['klasse'].value_counts(normalize=True).round(3))
    
    print(f"\nFamilienstand Verteilung:")
    print(train_data['familienstand'].value_counts())
    
    print(f"\nRisikofaktoren Verteilung:")  
    print(train_data['risikofaktoren'].value_counts())
    
    print(f"\nEinkommen Statistiken:")
    print(train_data['einkommen'].describe())
    
    # Erste paar Zeilen anzeigen
    print(f"\n=== BEISPIEL TRAININGSDATEN ===")
    print(train_data.head(10))
    
    return train_data, test_data, new_applications_without_class

def load_and_use_csv_data():
    """
    Beispiel: Wie man die CSV-Dateien lädt und verwendet
    """
    print("\n=== CSV DATEIEN LADEN UND VERWENDEN ===")
    
    try:
        # CSV laden
        train_df = pd.read_csv('kreditdaten_training.csv')
        test_df = pd.read_csv('kreditdaten_test.csv')
        new_df = pd.read_csv('neue_kreditantraege.csv')
        
        print(f"✓ Training CSV geladen: {len(train_df)} Zeilen")
        print(f"✓ Test CSV geladen: {len(test_df)} Zeilen") 
        print(f"✓ Neue Anträge CSV geladen: {len(new_df)} Zeilen")
        
        # Datentypen anzeigen
        print(f"\nDatentypen:")
        print(train_df.dtypes)
        
        # Nach fehlenden Werten suchen
        print(f"\nFehlende Werte:")
        print(train_df.isnull().sum())
        
        return train_df, test_df, new_df
        
    except FileNotFoundError as e:
        print(f"❌ Fehler beim Laden: {e}")
        print("Führen Sie zuerst create_csv_files() aus!")
        return None, None, None

if __name__ == "__main__":
    print("=== CSV TESTDATEN GENERATOR FÜR KREDITKLASSIFIZIERUNG ===\n")
    
    # CSV-Dateien erstellen
    train_data, test_data, new_data = create_csv_files()
    
    print(f"\n" + "="*60)
    print("ERSTELLTE DATEIEN:")
    print("• kreditdaten_training.csv - 500 Datensätze zum Trainieren")
    print("• kreditdaten_test.csv - 100 Datensätze zum Testen")  
    print("• neue_kreditantraege.csv - 50 neue Anträge ohne Klassifikation")
    print("="*60)
    
    # Beispiel für das Laden
    loaded_train, loaded_test, loaded_new = load_and_use_csv_data()
    
    print(f"\n=== ANWENDUNGSBEISPIEL ===")
    print("So können Sie die CSV-Dateien in Ihrem ML-Code verwenden:")
    print("""
# CSV laden
import pandas as pd
df = pd.read_csv('kreditdaten_training.csv')

# Features und Target trennen  
X = df[['einkommen', 'alter', 'beschaeftigung_jahre', 'schulden', 'familienstand', 'risikofaktoren']]
y = df['klasse']

# Kategorische Variablen kodieren
from sklearn.preprocessing import LabelEncoder
le_familienstand = LabelEncoder()
X['familienstand_encoded'] = le_familienstand.fit_transform(X['familienstand'])
# ... etc.""") 