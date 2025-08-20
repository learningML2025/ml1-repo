import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from collections import Counter

# 1. Daten generieren
# Annahme: 30 Schüler, 3 Fächer (Mathematik, Physik, Deutsch)
np.random.seed(42) # Für Reproduzierbarkeit der Ergebnisse

num_students = 30
subjects = ['Mathematik', 'Physik', 'Deutsch']
grades_data = {subject: np.random.randint(40, 101, num_students) for subject in subjects}
df = pd.DataFrame(grades_data)

# Berechnung einer "Gesamtpunktzahl" (z.B. Durchschnitt) für jeden Schüler
df['Gesamtpunktzahl'] = df[subjects].mean(axis=1)

# Definition der Notenkategorien und Zuordnung basierend auf der Gesamtpunktzahl
# Dies ist ein Schritt des Feature Engineerings, bei dem wir unsere Labels definieren.
# Die Noten werden hier numerisch von 0 bis 4 gemappt, da Scikit-learn dies erwartet.
# 0: mangelhaft, 1: ausreichend, 2: befriedigend, 3: gut, 4: sehr gut
def assign_grade_category(score):
    if score >= 90:
        return 4 # "sehr gut"
    elif score >= 80:
        return 3 # "gut"
    elif score >= 65:
        return 2 # "Befriedigend"
    elif score >= 50:
        return 1 # "ausreichend"
    else:
        return 0 # "mangelhaft"

df['Noten_Kategorie_Numerisch'] = df['Gesamtpunktzahl'].apply(assign_grade_category)

# Für die bessere Lesbarkeit des Reports später: Namen der Notenkategorien
grade_names = {
    0: "mangelhaft",
    1: "ausreichend",
    2: "Befriedigend",
    3: "gut",
    4: "sehr gut"
}
df['Noten_Kategorie'] = df['Noten_Kategorie_Numerisch'].map(grade_names)

print("Beispieldaten der Schüler und ihrer Noten:")
print(df.head())
print("\nVerteilung der Notenkategorien:")
print(df['Noten_Kategorie'].value_counts()) # Überprüfen der Label-Verteilung [14]

# 2. Daten für das Modell vorbereiten
X = df[subjects].values  # Features (Noten in den Fächern)
y = df['Noten_Kategorie_Numerisch'].values # Zielvariable (Notenkategorie)

# 3. Daten in Trainings- und Testsätze aufteilen
# 20% der Daten werden für den Test verwendet [14]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# 'stratify=y' stellt sicher, dass die Proportionen der Klassen in den Trainings- und Testdaten erhalten bleiben [14].

print(f"\nTrainingsdaten-Größe: {len(y_train)} Schüler")
print(f"Testdaten-Größe: {len(y_test)} Schüler")

# 4. Features skalieren
# Die Skalierung ist wichtig für gradientenbasierte Algorithmen wie Logistic Regression [16].
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # Skalierer auf Trainingsdaten anpassen und transformieren [18]
X_test_scaled = scaler.transform(X_test)       # Testdaten mit demselben Skalierer transformieren [18]

# 5. Klassifikationsmodell trainieren (Logistische Regression für Multiklassen)
# LogisticRegression in scikit-learn kann direkt für Multiklassen-Klassifizierung verwendet werden
# (verwendet intern Softmax-Regression für K > 2 Klassen) [9, 10].
model = LogisticRegression(multi_class='multinomial', solver='lbfgs', max_iter=1000, random_state=42)
# 'multi_class='multinomial'' aktiviert die Softmax-Regression für mehr als zwei Klassen [9].
# 'solver='lbfgs'' ist ein gängiger Optimierer [19].
model.fit(X_train_scaled, y_train) # Modell auf den skalierten Trainingsdaten trainieren [20]

# 6. Vorhersagen auf dem Testset treffen
y_pred = model.predict(X_test_scaled) # Vorhersagen für die Testdaten [21]

# 7. Modellleistung bewerten
# classification_report bietet detaillierte Metriken pro Klasse und Gesamtdurchschnitte [17].
print("\nKlassifizierungsbericht auf dem Testset:")
print(classification_report(y_test, y_pred, target_names=[grade_names[i] for i in sorted(grade_names.keys())]))

# Beispiel für eine neue Vorhersage
new_student_scores = np.array([[4, 22, 23]]) # Math, Physics, German scores for a new student
new_student_scores_scaled = scaler.transform(new_student_scores) # Neue Daten skalieren [18]
predicted_category_numeric = model.predict(new_student_scores_scaled)
predicted_category_name = grade_names[predicted_category_numeric]

print(f"\nDie vorhergesagte Notenkategorie für den neuen Schüler mit Noten {new_student_scores} ist: {predicted_category_name}")
