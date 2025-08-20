import numpy as np

print("=== NumPy random.choice() - Detaillierte Erklärung ===\n")

# Grundlegende Syntax
print("GRUNDLEGENDE SYNTAX:")
print("np.random.choice(a, size=None, replace=True, p=None)")
print("- a: Array oder Integer (Auswahlmöglichkeiten)")
print("- size: Anzahl/Form der zu ziehenden Elemente")
print("- replace: Mit (True) oder ohne (False) Zurücklegen")
print("- p: Wahrscheinlichkeiten für jedes Element")
print("\n" + "="*60 + "\n")

# 1. Einfachste Verwendung - Integer als Input
print("1. INTEGER ALS INPUT (Zahlen von 0 bis n-1):")
print("np.random.choice(5)  # Wählt zufällig aus [0, 1, 2, 3, 4]")
result = np.random.choice(5)
print(f"Ergebnis: {result}")

print("\nnp.random.choice(10, size=3)  # 3 zufällige Zahlen aus [0-9]")
result = np.random.choice(10, size=3)
print(f"Ergebnis: {result}")
print()

# 2. Array/Liste als Input
print("2. ARRAY/LISTE ALS INPUT:")
farben = ['rot', 'blau', 'grün', 'gelb', 'lila']
print(f"Auswahl aus: {farben}")

print("\nEin einzelnes Element:")
result = np.random.choice(farben)
print(f"np.random.choice(farben) → {result}")

print("\nMehrere Elemente:")
result = np.random.choice(farben, size=3)
print(f"np.random.choice(farben, size=3) → {result}")
print()

# 3. Size Parameter - verschiedene Formen
print("3. SIZE PARAMETER - VERSCHIEDENE FORMEN:")
zahlen = [10, 20, 30, 40, 50]

print("size=5 (1D Array):")
result = np.random.choice(zahlen, size=5)
print(f"Ergebnis: {result}")

print("\nsize=(2, 3) (2D Array):")
result = np.random.choice(zahlen, size=(2, 3))
print(f"Ergebnis:\n{result}")

print("\nsize=(2, 2, 3) (3D Array):")
result = np.random.choice(zahlen, size=(2, 2, 3))
print(f"Ergebnis:\n{result}")
print()

# 4. Replace Parameter
print("4. REPLACE PARAMETER (Mit/Ohne Zurücklegen):")
buchstaben = ['A', 'B', 'C', 'D']

print("replace=True (Standard - mit Zurücklegen):")
result = np.random.choice(buchstaben, size=6, replace=True)
print(f"6 Elemente aus 4: {result}")
print("→ Elemente können mehrfach vorkommen")

print("\nreplace=False (ohne Zurücklegen):")
result = np.random.choice(buchstaben, size=3, replace=False)
print(f"3 Elemente aus 4: {result}")
print("→ Jedes Element kann nur einmal vorkommen")

print("\nVersuch: 5 Elemente aus 4 ohne Zurücklegen:")
try:
    result = np.random.choice(buchstaben, size=5, replace=False)
    print(result)
except ValueError as e:
    print(f"FEHLER: {e}")
    print("→ Nicht möglich: Mehr Elemente ziehen als verfügbar")
print()

# 5. Wahrscheinlichkeiten (p Parameter)
print("5. WAHRSCHEINLICHKEITEN (p Parameter):")
optionen = ['Apfel', 'Banane', 'Orange', 'Traube']
wahrscheinlichkeiten = [0.5, 0.3, 0.15, 0.05]  # Summe muss 1.0 sein

print(f"Optionen: {optionen}")
print(f"Wahrscheinlichkeiten: {wahrscheinlichkeiten}")
print("→ Apfel: 50%, Banane: 30%, Orange: 15%, Traube: 5%")

print("\n100 gewichtete Ziehungen:")
result = np.random.choice(optionen, size=100, p=wahrscheinlichkeiten)
unique, counts = np.unique(result, return_counts=True)
print("Häufigkeiten:")
for opt, count in zip(unique, counts):
    print(f"  {opt}: {count}x ({count}%)")
print()

# 6. Praktische Beispiele
print("6. PRAKTISCHE BEISPIELE:")
print()

# Beispiel 1: Würfelsimulation
print("a) WÜRFELSIMULATION:")
wuerfel = np.random.choice([1, 2, 3, 4, 5, 6], size=10)
print(f"10 Würfelwürfe: {wuerfel}")
print(f"Durchschnitt: {wuerfel.mean():.2f}")
print()

# Beispiel 2: Zufällige Stichprobe aus Daten
print("b) ZUFÄLLIGE STICHPROBE AUS DATEN:")
alle_ids = np.arange(1, 1001)  # IDs von 1 bis 1000
stichprobe = np.random.choice(alle_ids, size=10, replace=False)
print(f"Zufällige 10 IDs: {sorted(stichprobe)}")
print()

# Beispiel 3: Gewichtete Zufallsauswahl für A/B Testing
print("c) A/B TESTING MIT GEWICHTUNG:")
varianten = ['Variante_A', 'Variante_B', 'Variante_C']
gewichte = [0.5, 0.3, 0.2]  # 50% A, 30% B, 20% C

nutzer_zuordnungen = np.random.choice(varianten, size=20, p=gewichte)
unique, counts = np.unique(nutzer_zuordnungen, return_counts=True)
print("20 Nutzer zugeordnet:")
for var, count in zip(unique, counts):
    print(f"  {var}: {count} Nutzer")
print()

# Beispiel 4: Simulation von Kundenbewertungen
print("d) SIMULATION VON KUNDENBEWERTUNGEN:")
bewertungen = [1, 2, 3, 4, 5]
# Realistische Verteilung: Mehr 4er und 5er Bewertungen
probs = [0.05, 0.10, 0.20, 0.35, 0.30]

kunden_bewertungen = np.random.choice(bewertungen, size=50, p=probs)
print(f"50 Kundenbewertungen: {kunden_bewertungen}")

# Statistiken
unique, counts = np.unique(kunden_bewertungen, return_counts=True)
print("\nVerteilung:")
for stern, anzahl in zip(unique, counts):
    sterne = "★" * stern + "☆" * (5-stern)
    print(f"  {sterne} ({stern}): {anzahl}x ({anzahl/50*100:.0f}%)")

print(f"\nDurchschnittsbewertung: {kunden_bewertungen.mean():.2f}")
print()

# 7. Häufige Fehler und Tipps
print("7. HÄUFIGE FEHLER UND TIPPS:")
print()

print("HÄUFIGE FEHLER:")
print("❌ Wahrscheinlichkeiten summieren nicht zu 1.0:")
try:
    np.random.choice(['A', 'B'], p=[0.3, 0.5])  # Summe = 0.8
except ValueError as e:
    print(f"   Fehler: {e}")

print("\n❌ replace=False mit size > Anzahl Elemente:")
try:
    np.random.choice([1, 2, 3], size=5, replace=False)
except ValueError as e:
    print(f"   Fehler: Cannot take a larger sample than population")

print("\n✅ TIPPS:")
print("• Setze np.random.seed() für reproduzierbare Ergebnisse")
print("• Verwende replace=False für Stichproben ohne Duplikate")
print("• Prüfe dass Wahrscheinlichkeiten zu 1.0 summieren")
print("• Nutze size=(rows, cols) für 2D Arrays")
print()

# 8. Vergleich mit anderen Methoden
print("8. VERGLEICH MIT ANDEREN METHODEN:")
print()

daten = [10, 20, 30, 40, 50]

print("np.random.choice() vs. Alternativen:")
print(f"Daten: {daten}")
print()

# random.choice (Python Standard)
import random
print("Python random.choice() - nur EIN Element:")
print(f"random.choice(daten) → {random.choice(daten)}")

print("\nnp.random.choice() - flexible Anzahl:")
print(f"np.random.choice(daten, size=3) → {np.random.choice(daten, size=3)}")

print("\nnp.random.shuffle() - alle Elemente mischen:")
shuffled = daten.copy()
np.random.shuffle(shuffled)
print(f"Nach shuffle: {shuffled}")

print("\nnp.random.permutation() - neue gemischte Kopie:")
permuted = np.random.permutation(daten)
print(f"Permutation: {permuted}")

print("\n" + "="*60)
print("np.random.choice() ist ideal für:")
print("✓ Gewichtete Zufallsauswahl")
print("✓ Stichproben mit/ohne Zurücklegen")
print("✓ Simulation von Ereignissen")
print("✓ A/B Testing")
print("✓ Monte-Carlo Simulationen")