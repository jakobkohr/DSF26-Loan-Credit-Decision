# DSF26 Loan Credit Decision — Findings & Approach

## Ergebnis
- **CV-Accuracy (5-fold, stratified): 0.8576** (CatBoost depth=7) — bestes Modell.
- Temporale Validierung (Training ≤2025 → Validierung 2026): ~0.848 → kein nennenswerter Drift, CV-Schätzung ist verlässlich.
- Submission: `submission.csv` (Approval-Rate 52.5%, Train-Basisrate 52.0%)
- Finales Modell: **CatBoost** (depth=7, lr=0.04, L2=5), über 3 Seeds gemittelt. Script: `final_submit.py`.

### Modellvergleich (5-fold CV, identische Folds)
| Modell | Accuracy |
|---|---|
| **CatBoost (depth 7)** | **0.8576** |
| CatBoost (depth 6) | 0.8563 |
| LightGBM (getuned) | 0.8535 |
| XGBoost | 0.8506 |
| Ensembles (alle Kombis) | ≤ 0.8564 → kein Gewinn ggü. CatBoost solo |

Getestet, aber **verworfen** (verschlechterten die CV): Target-Encoding der Analyst-Templates, Distillation von `external_pd_score`, zusätzliche Missing-Flags/Interaktions-Features. Das Plateau bei ~0.857 zeigt: der Rest-Fehler liegt im Überlappungsbereich, wo Analysten nach nicht beobachtbaren Informationen entschieden — dort ist mit den gegebenen, sauberen Variablen kein weiterer Gewinn zu holen.

## Datenbereinigung (Kernpunkte für den Report)
1. **Zwei Legacy-Quellen, am Datumsformat erkennbar**: `2022-06-08` (ISO) vs. `Apr-2026`. Die Mon-YYYY-Quelle speichert `ann_income`/`other_income` in **Tausendern** → ×1000 harmonisiert. (Beleg: Verteilungen 3–250 vs. 3.000–250.000, perfekt korreliert mit Datumsformat.)
2. **`prev_default`**: Legacy-Encodings `0`/`No` und `1`/`Yes` vereinheitlicht. Defaulter: ~7% Approval vs. ~54% sonst.
3. **`risk_indicator_1` ≡ `risk_indicator_2`** (Korrelation 1.0, doppelter Aggregator-Feed) → zu einem Feature gemerged.
4. **Credit-Scores** (FICO/Vantage/SCHUFA, je 90–97% missing): auf [0,1] normalisiert und zu einem Score kombiniert (17% Abdeckung) + Verfügbarkeits-Flag.
5. **`age`** aus `birth_year` + Antragsjahr imputiert (Konsistenz geprüft: Abweichung 0/−1 Jahre).
6. **`analyst_opinion`**: 60 Standard-Templates in 3 Sentiment-Gruppen (negativ → 32% Approval, neutral → 80%, positiv → 96%). Als Kategorie + Sentiment-Feature genutzt.
7. Abgeleitete Features: `loan_to_income`, `income_per_head`, `total_income`.

## Bewusst ausgeschlossene Variablen (wichtig fürs Grading)
- **`internal_code` — LEAKAGE.** Korrelation 0.92 mit dem Target; ein simpler Schwellwert (>51) erreicht allein 99.2% Train-Accuracy. Bimodale Verteilung perfekt nach Entscheidung getrennt → mit hoher Sicherheit ein *nach* der Entscheidung vergebener Verarbeitungscode. Verwendung verstößt gegen die Competition-Regel "no data leakage, no label inference" und wäre in Produktion nutzlos (existiert vor der Entscheidung nicht).
- **`religion`, `race` — geschützte Merkmale.** Verwendung in Kreditentscheidungen ist regulatorisch unzulässig (z.B. ECOA/Fair Lending, EU-Antidiskriminierungsrecht). Sensitivitätsanalyse: nur +0.7pp Accuracy (0.860 vs. 0.853) → Ausschluss kostet fast nichts und ist die einzig verteidigbare Wahl.
- **`external_pd_score`** — in den Testdaten zu 100% fehlend, daher unbrauchbar.
- **`id`** — Identifier.

## Validierung
- 5-fold stratified CV, Threshold 0.5 (Optimierung auf OOF brachte nichts: Klassen nahezu balanciert).
- Zusätzliche temporale Validierung wegen Zeitsplit im Test (alle Test-Samples = Mai 2026).
- Tuning-Plateau bei ~0.853; Blending mehrerer Konfigurationen/Seeds ohne Verbesserung → Rest-Fehler liegt im Überlappungsbereich, wo Analysten nach nicht beobachtbaren Informationen entschieden.

## Reproduktion
`python3 pipeline.py` (benötigt pandas, scikit-learn, lightgbm; Seed 42 fixiert).
