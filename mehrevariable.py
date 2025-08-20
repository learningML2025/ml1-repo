import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

class KreditKlassifizierer:
    def __init__(self):
        self.scaler = StandardScaler()
        self.le_familienstand = LabelEncoder()
        self.le_output = LabelEncoder()
        self.models = {
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42)
        }
        self.trained_models = {}
        
    def generate_sample_data(self, n_samples=1000):
        """Generiert Beispieldaten für das Kreditbewertungssystem"""
        np.random.seed(42)
        
        # Input Features
        einkommen = np.random.normal(50000, 20000, n_samples)
        einkommen = np.clip(einkommen, 20000, 150000)  # Realistische Grenzen
        
        beschaeftigung_jahre = np.random.exponential(5, n_samples)
        beschaeftigung_jahre = np.clip(beschaeftigung_jahre, 0, 40)
        
        schulden = np.random.exponential(20000, n_samples)
        schulden = np.clip(schulden, 0, 100000)
        
        familienstand_options = ['ledig', 'verheiratet', 'geschieden', 'verwitwet']
        familienstand = np.random.choice(familienstand_options, n_samples)
        
        risikofaktoren = np.random.poisson(2, n_samples)  # 0-10 Risikofaktoren
        risikofaktoren = np.clip(risikofaktoren, 0, 10)
        
        # Logik für Output-Generierung basierend auf Inputs
        scores = []
        for i in range(n_samples):
            score = 0
            
            # Einkommen Bewertung
            if einkommen[i] > 80000:
                score += 3
            elif einkommen[i] > 50000:
                score += 2
            elif einkommen[i] > 30000:
                score += 1
            
            # Beschäftigungsjahre Bewertung
            if beschaeftigung_jahre[i] > 10:
                score += 2
            elif beschaeftigung_jahre[i] > 5:
                score += 1
            elif beschaeftigung_jahre[i] < 1:
                score -= 1
            
            # Schulden Bewertung
            schulden_zu_einkommen = schulden[i] / einkommen[i]
            if schulden_zu_einkommen < 0.2:
                score += 2
            elif schulden_zu_einkommen < 0.4:
                score += 1
            elif schulden_zu_einkommen > 0.8:
                score -= 2
            
            # Familienstand Bewertung
            if familienstand[i] == 'verheiratet':
                score += 1
            elif familienstand[i] == 'geschieden':
                score -= 0.5
            
            # Risikofaktoren Bewertung
            score -= risikofaktoren[i] * 0.5
            
            scores.append(score)
        
        # Output-Klassen basierend auf Score
        output = []
        for score in scores:
            if score >= 4:
                output.append('genehmigt')
            elif score >= 2:
                output.append('bedingt_genehmigt')
            elif score >= 0:
                output.append('noch_klaeren')
            else:
                output.append('abgelehnt')
        
        # DataFrame erstellen
        data = pd.DataFrame({
            'einkommen': einkommen,
            'beschaeftigung_jahre': beschaeftigung_jahre,
            'schulden': schulden,
            'familienstand': familienstand,
            'risikofaktoren': risikofaktoren,
            'status': output
        })
        
        return data
    
    def preprocess_data(self, data):
        """Preprocessing der Daten"""
        # Kopie erstellen
        processed_data = data.copy()
        
        # Familienstand kodieren
        processed_data['familienstand_encoded'] = self.le_familienstand.fit_transform(processed_data['familienstand'])
        
        # Features für Training vorbereiten
        feature_columns = ['einkommen', 'beschaeftigung_jahre', 'schulden', 'familienstand_encoded', 'risikofaktoren']
        X = processed_data[feature_columns]
        y = processed_data['status']
        
        # Features skalieren
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=feature_columns)
        
        return X_scaled, y
    
    def train_models(self, X, y):
        """Trainiert alle Modelle"""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTrainiere {name}...")
            
            # Model trainieren
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            
            # Vorhersagen
            y_pred = model.predict(X_test)
            
            # Bewertung
            accuracy = accuracy_score(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'y_test': y_test,
                'y_pred': y_pred
            }
            
            print(f"{name} Accuracy: {accuracy:.4f}")
            print(f"\nClassification Report für {name}:")
            print(classification_report(y_test, y_pred))
        
        return results, X_test, y_test
    
    def predict_single(self, einkommen, beschaeftigung_jahre, schulden, familienstand, risikofaktoren, model_name='Random Forest'):
        """Macht eine Vorhersage für einen einzelnen Fall"""
        # Input vorbereiten
        familienstand_encoded = self.le_familienstand.transform([familienstand])[0]
        
        # Feature-Array erstellen
        features = np.array([[einkommen, beschaeftigung_jahre, schulden, familienstand_encoded, risikofaktoren]])
        
        # Skalieren
        features_scaled = self.scaler.transform(features)
        
        # Vorhersage
        model = self.trained_models[model_name]
        prediction = model.predict(features_scaled)[0]
        
        # Wahrscheinlichkeiten (falls verfügbar)
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features_scaled)[0]
            class_names = model.classes_
            prob_dict = dict(zip(class_names, probabilities))
        else:
            prob_dict = None
        
        return prediction, prob_dict
    
    def plot_results(self, results):
        """Visualisiert die Ergebnisse"""
        # Accuracy Vergleich
        accuracies = [results[name]['accuracy'] for name in results.keys()]
        model_names = list(results.keys())
        
        plt.figure(figsize=(12, 8))
        
        # Subplot 1: Accuracy Vergleich
        plt.subplot(2, 2, 1)
        bars = plt.bar(model_names, accuracies, color=['skyblue', 'lightgreen', 'salmon'])
        plt.title('Model Accuracy Vergleich')
        plt.ylabel('Accuracy')
        plt.ylim(0, 1)
        
        # Werte auf Balken anzeigen
        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{acc:.3f}', ha='center', va='bottom')
        
        # Subplot 2-4: Confusion Matrices für die drei Modelle
        for i, (name, result) in enumerate(results.items(), 2):
            plt.subplot(2, 2, i)
            cm = confusion_matrix(result['y_test'], result['y_pred'])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['abgelehnt', 'bedingt_genehmigt', 'genehmigt', 'noch_klaeren'],
                       yticklabels=['abgelehnt', 'bedingt_genehmigt', 'genehmigt', 'noch_klaeren'])
            plt.title(f'Confusion Matrix - {name}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            
            if i == 4:  # Nur 3 Subplots für Confusion Matrices
                break
        
        plt.tight_layout()
        plt.show()

# Hauptprogramm
def main():
    # Klassifizierer initialisieren
    klassifizierer = KreditKlassifizierer()
    
    # Beispieldaten generieren
    print("Generiere Beispieldaten...")
    data = klassifizierer.generate_sample_data(1000)
    
    # Datenverteilung anzeigen
    print("\nDatenverteilung:")
    print(data['status'].value_counts())
    print(f"\nDataset shape: {data.shape}")
    print(f"\nErste 5 Zeilen:")
    print(data.head())
    
    # Daten vorverarbeiten
    print("\nVerarbeite Daten...")
    X, y = klassifizierer.preprocess_data(data)
    
    # Modelle trainieren
    print("\nTrainiere Modelle...")
    results, X_test, y_test = klassifizierer.train_models(X, y)
    
    # Ergebnisse visualisieren
  ##  klassifizierer.plot_results(results)
    
    # Beispiel-Vorhersagen
    print("\n" + "="*50)
    print("BEISPIEL-VORHERSAGEN")
    print("="*50)
    test_cases = [
        (75000, 8, 15000, 'verheiratet', 1)
        ]
    test_cases2 = [
        (75000, 8, 15000, 'verheiratet', 1),  # Guter Fall
        (30000, 2, 45000, 'ledig', 4),        # Schlechter Fall
        (50000, 5, 25000, 'geschieden', 2),   # Mittlerer Fall
        (90000, 15, 10000, 'verheiratet', 0),  # Sehr guter Fall
        (90000, 6, 10000, 'ledig', 10)
    ]
    
    for i, (einkommen, jahre, schulden, familienstand, risiko) in enumerate(test_cases, 1):
        print(f"\nTest Fall {i}:")
        print(f"Einkommen: €{einkommen:,}, Beschäftigung: {jahre} Jahre")
        print(f"Schulden: €{schulden:,}, Familienstand: {familienstand}")
        print(f"Risikofaktoren: {risiko}")
        
        # Vorhersage mit Random Forest
        prediction, probabilities = klassifizierer.predict_single(
            einkommen, jahre, schulden, familienstand, risiko
        )
        
        print(f"********** Vorhersage: {prediction}")
        
        if probabilities:
            print("Wahrscheinlichkeiten:")
            for class_name, prob in probabilities.items():
                print(f"  {class_name}: {prob:.3f}")


if __name__ == "__main__":
    main()