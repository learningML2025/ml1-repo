import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Trainingsdaten erstellen
def create_training_data():
    """Erstellt Beispiel-Trainingsdaten für Kreditklassifizierung"""
    data = {
        'einkommen': [70000, 45000, 25000, 80000, 35000, 20000, 55000, 90000, 
                     65000, 30000, 75000, 40000, 15000, 85000, 50000, 22000,
                     60000, 38000, 95000, 28000, 72000, 33000, 18000, 82000],
        'alter': [40, 32, 23, 45, 28, 21, 35, 50, 38, 26, 42, 30, 20, 48, 33, 24,
                 37, 29, 52, 25, 41, 27, 22, 46],
        'beschaeftigung_jahre': [10, 5, 1, 15, 3, 0.5, 7, 20, 9, 2, 12, 4, 0.2, 18, 6, 1.5,
                               8, 3.5, 22, 2.5, 11, 3, 0.8, 16],
        'schulden': [8000, 15000, 30000, 5000, 20000, 35000, 12000, 3000, 
                    10000, 25000, 6000, 18000, 40000, 4000, 14000, 32000,
                    9000, 22000, 2000, 28000, 7000, 19000, 38000, 5500],
        'familienstand': ['Verheiratet', 'Ledig', 'Ledig', 'Verheiratet', 'Ledig', 'Ledig', 
                         'Verheiratet', 'Witwe', 'Verheiratet', 'Ledig', 'Verheiratet', 'Ledig',
                         'Ledig', 'Verheiratet', 'Ledig', 'Ledig', 'Verheiratet', 'Ledig',
                         'Witwe', 'Ledig', 'Verheiratet', 'Ledig', 'Ledig', 'Verheiratet'],
        'risikofaktoren': ['Nichtraucher', 'Raucher', 'Schnelles Auto', 'Nichtraucher', 
                          'Raucher', 'Schnelles Auto', 'Nichtraucher', 'Nichtraucher',
                          'Raucher', 'Schnelles Auto', 'Nichtraucher', 'Raucher',
                          'Raucher + Schnelles Auto', 'Nichtraucher', 'Schnelles Auto', 'Raucher + Schnelles Auto',
                          'Nichtraucher', 'Raucher', 'Nichtraucher', 'Schnelles Auto',
                          'Nichtraucher', 'Raucher', 'Raucher + Schnelles Auto', 'Nichtraucher'],
        'klasse': ['Genehmigt', 'Bedingt genehmigt', 'Abgelehnt', 'Genehmigt', 
                  'Bedingt genehmigt', 'Abgelehnt', 'Bedingt genehmigt', 'Genehmigt',
                  'Bedingt genehmigt', 'Abgelehnt', 'Genehmigt', 'Bedingt genehmigt', 
                  'Abgelehnt', 'Genehmigt', 'Bedingt genehmigt', 'Abgelehnt',
                  'Genehmigt', 'Bedingt genehmigt', 'Genehmigt', 'Abgelehnt',
                  'Genehmigt', 'Bedingt genehmigt', 'Abgelehnt', 'Genehmigt']
    }
    return pd.DataFrame(data)

# 2. Daten vorbereiten und Modell trainieren
def train_credit_classifier():
    """Trainiert das Klassifizierungsmodell"""
    
    # Daten laden
    df = create_training_data()
    print("Trainingsdaten:")
    print(df.head(10))
    print(f"\nAnzahl Datenpunkte: {len(df)}")
    print(f"Klassenverteilung:\n{df['klasse'].value_counts()}")
    
    # Kategorische Variablen in numerische umwandeln
    label_encoders = {}
    
    # Familienstand kodieren
    le_familienstand = LabelEncoder()
    df['familienstand_encoded'] = le_familienstand.fit_transform(df['familienstand'])
    label_encoders['familienstand'] = le_familienstand
    
    # Risikofaktoren kodieren  
    le_risiko = LabelEncoder()
    df['risiko_encoded'] = le_risiko.fit_transform(df['risikofaktoren'])
    label_encoders['risikofaktoren'] = le_risiko
    
    print(f"\n=== KODIERUNG KATEGORISCHER VARIABLEN ===")
    print("Familienstand:")
    for i, klasse in enumerate(le_familienstand.classes_):
        print(f"  {klasse} → {i}")
    
    print("Risikofaktoren:")
    for i, klasse in enumerate(le_risiko.classes_):
        print(f"  {klasse} → {i}")
    
    # Features und Zielvariable trennen (jetzt mit 6 Merkmalen)
    X = df[['einkommen', 'alter', 'beschaeftigung_jahre', 'schulden', 'familienstand_encoded', 'risiko_encoded']]
    y = df['klasse']
    
    print(f"\nFeature-Matrix Shape: {X.shape}")
    print("Features:", X.columns.tolist())
    
    # Daten in Training und Test aufteilen
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Daten standardisieren (für bessere Performance)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Random Forest Classifier trainieren
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_scaled, y_train)
    
    # Vorhersagen auf Testdaten
    y_pred = clf.predict(X_test_scaled)
    
    # Ergebnisse anzeigen
    print(f"\n=== MODELL-EVALUATION ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(f"\nDetaillierter Bericht:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Abgelehnt', 'Bedingt genehmigt', 'Genehmigt'],
                yticklabels=['Abgelehnt', 'Bedingt genehmigt', 'Genehmigt'])
    plt.title('Confusion Matrix')
    plt.ylabel('Tatsächliche Klasse')
    plt.xlabel('Vorhergesagte Klasse')
    plt.show()
    
    # Feature Importance
    feature_names = ['Einkommen', 'Alter', 'Beschäftigungsjahre', 'Schulden', 'Familienstand', 'Risikofaktoren']
    importance = clf.feature_importances_
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(feature_names, importance)
    plt.title('Feature Importance - Welche Merkmale sind am wichtigsten?')
    plt.ylabel('Wichtigkeit')
    plt.xticks(rotation=45)
    
    # Werte auf den Balken anzeigen
    for bar, imp in zip(bars, importance):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{imp:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    return clf, scaler, label_encoders

# 3. Neue Vorhersagen machen
def predict_new_applications(model, scaler, label_encoders):
    """Macht Vorhersagen für neue Kreditanträge"""
    
    # Beispiel neue Kunden (jetzt mit 6 Merkmalen)
    neue_kunden = pd.DataFrame({
        'einkommen': [48000, 75000, 22000, 65000, 55000],
        'alter': [29, 43, 24, 36, 31],
        'beschaeftigung_jahre': [4, 12, 1.5, 8, 6],
        'schulden': [18000, 8000, 32000, 11000, 15000],
        'familienstand': ['Ledig', 'Verheiratet', 'Ledig', 'Witwe', 'Verheiratet'],
        'risikofaktoren': ['Raucher', 'Nichtraucher', 'Raucher + Schnelles Auto', 'Schnelles Auto', 'Nichtraucher']
    })
    
    print(f"\n=== NEUE VORHERSAGEN ===")
    print("Neue Kreditanträge:")
    print(neue_kunden)
    
    # Kategorische Variablen kodieren
    neue_kunden['familienstand_encoded'] = label_encoders['familienstand'].transform(neue_kunden['familienstand'])
    neue_kunden['risiko_encoded'] = label_encoders['risikofaktoren'].transform(neue_kunden['risikofaktoren'])
    
    # Features für Vorhersage vorbereiten
    X_neue = neue_kunden[['einkommen', 'alter', 'beschaeftigung_jahre', 'schulden', 'familienstand_encoded', 'risiko_encoded']]
    
    # Daten standardisieren
    X_neue_scaled = scaler.transform(X_neue)
    
    # Vorhersagen machen
    vorhersagen = model.predict(X_neue_scaled)
    wahrscheinlichkeiten = model.predict_proba(X_neue_scaled)
    
    # Ergebnisse anzeigen
    klassen = model.classes_
    print(f"\nVorhersage-Ergebnisse:")
    print("-" * 80)
    
    for i, (_, kunde) in enumerate(neue_kunden.iterrows()):
        print(f"Kunde {i+1}:")
        print(f"  Einkommen: {kunde['einkommen']:,}€, Alter: {kunde['alter']}, "
              f"Berufserfahrung: {kunde['beschaeftigung_jahre']} Jahre")
        print(f"  Schulden: {kunde['schulden']:,}€, Familienstand: {kunde['familienstand']}")
        print(f"  Risikofaktoren: {kunde['risikofaktoren']}")
        print(f"  → Vorhersage: {vorhersagen[i]}")
        print(f"  → Wahrscheinlichkeiten:")
        for j, klasse in enumerate(klassen):
            print(f"     {klasse}: {wahrscheinlichkeiten[i][j]:.3f}")
        print()

# 4. Datenanalyse der neuen Features
def analyze_categorical_features():
    """Analysiert den Einfluss der kategorischen Features"""
    df = create_training_data()
    
    # Analyse Familienstand vs Kreditentscheidung
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    familienstand_kreuz = pd.crosstab(df['familienstand'], df['klasse'])
    familienstand_kreuz.plot(kind='bar', ax=plt.gca())
    plt.title('Kreditentscheidung nach Familienstand')
    plt.ylabel('Anzahl')
    plt.xticks(rotation=45)
    plt.legend(title='Kreditentscheidung')
    
    # Analyse Risikofaktoren vs Kreditentscheidung
    plt.subplot(1, 3, 2)
    risiko_kreuz = pd.crosstab(df['risikofaktoren'], df['klasse'])
    risiko_kreuz.plot(kind='bar', ax=plt.gca())
    plt.title('Kreditentscheidung nach Risikofaktoren')
    plt.ylabel('Anzahl')
    plt.xticks(rotation=45)
    plt.legend(title='Kreditentscheidung')
    
    # Kombinierte Analyse
    plt.subplot(1, 3, 3)
    einkommen_nach_klasse = df.groupby('klasse')['einkommen'].mean()
    einkommen_nach_klasse.plot(kind='bar', ax=plt.gca())
    plt.title('Durchschnittseinkommen nach Kreditentscheidung')
    plt.ylabel('Einkommen (€)')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()
    
    print("=== KATEGORISCHE FEATURE-ANALYSE ===")
    print("\nFamilienstand vs Kreditentscheidung:")
    print(familienstand_kreuz)
    print(f"\nProzentuale Verteilung:")
    print(familienstand_kreuz.div(familienstand_kreuz.sum(axis=1), axis=0).round(3))
    
    print("\nRisikofaktoren vs Kreditentscheidung:")
    print(risiko_kreuz)
    print(f"\nProzentuale Verteilung:")
    print(risiko_kreuz.div(risiko_kreuz.sum(axis=1), axis=0).round(3))

# 4. Hauptprogramm ausführen
if __name__ == "__main__":
    print("=== ERWEITERTE KREDITKLASSIFIZIERUNG MIT 6 MERKMALEN ===\n")
    
    # Kategorische Features analysieren
    analyze_categorical_features()
    
    # Modell trainieren
    trained_model, trained_scaler, trained_encoders = train_credit_classifier()
    
    # Neue Vorhersagen machen
    predict_new_applications(trained_model, trained_scaler, trained_encoders)
    
    print("\n=== ZUSAMMENFASSUNG ===")
    print("Das erweiterte Modell berücksichtigt jetzt 6 Merkmale:")
    print("1. Einkommen (numerisch)")
    print("2. Alter (numerisch)")
    print("3. Beschäftigungsjahre (numerisch)")
    print("4. Schulden (numerisch)")
    print("5. Familienstand (kategorisch: Verheiratet, Ledig, Witwe)")
    print("6. Risikofaktoren (kategorisch: Nichtraucher, Raucher, Schnelles Auto, Kombinationen)")
    print("\nDas Modell klassifiziert in drei Kategorien:")
    print("• Genehmigt")
    print("• Bedingt genehmigt") 
    print("• Abgelehnt")
    print("\nKategorische Variablen werden automatisch in numerische Codes umgewandelt (Label Encoding).")