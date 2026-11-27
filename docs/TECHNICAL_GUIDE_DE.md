# Technische Vertiefung: Quantisierung

## 1. Drei unterschiedliche Ziele

Quantisierung kann Gewichte verkleinern, numerische Operationen verändern und auf passender Hardware die Inferenz beschleunigen. Diese Ziele müssen getrennt gemessen werden. Eine Datei mit gepackten INT4-Gewichten beweist eine kleinere Gewichtsdarstellung. Sie beweist noch keinen schnellen INT4-Kernel. Eine Fake-Quantisierung simuliert Zahlenfehler in Float-Operationen und beansprucht dadurch normalerweise weiterhin Float-Speicher zur Berechnung.

Dieses Projekt trainiert einen kleinen Bildklassifikator und untersucht numerische Formate mit vier, sechs und acht Bit. Es enthält eine lesbare Integer-Referenz für Faltung und lineare Schichten sowie echte Byte-Pakete für die Gewichte. Eine optimierte Deployment-Laufzeit ist ein separater nächster Schritt.

## 2. Das tatsächlich quantisierte Netz

Die Eingabe ist ein Graubild. Zunächst wird ein lokaler Mittelwert abgezogen. Dieser feste Float-Schritt reduziert langsam wechselnde Helligkeitsanteile und lässt lokale Kontraständerungen deutlicher erscheinen. Danach folgen zwei trainierbare 3×3-Faltungen mit ReLU und Max-Pooling. Adaptives Max-Pooling erzeugt 16×4×4 Merkmale; die lineare Schicht bildet sie auf zwei Klassen ab.

Quantisierte Operationen sind die beiden Faltungen und die lineare Schicht. Eingangsaktivierungen jeder Operation werden pro Tensor quantisiert. Gewichte werden standardmäßig pro Ausgabekanal quantisiert. Die Zwischenergebnisse werden zurückskaliert und bleiben außerhalb des Integer-Rechenkerns Float-Tensoren. Genau diese Ausführungsgrenze erklärt, weshalb das Projekt keine vollständig ganzzahlige Pipeline behauptet.

## 3. Skala und Zero Point herleiten

Ein kontinuierlicher Wertebereich muss auf endlich viele Codes abgebildet werden. Bei asymmetrischen acht Bit stehen Codes von 0 bis 255 zur Verfügung. Der beobachtete Bereich wird so erweitert, dass die reelle Null enthalten ist.

$$s = \frac{x_{max}-x_{min}}{q_{max}-q_{min}},\qquad z=\mathrm{round}(q_{min}-x_{min}/s).$$

Die Quantisierung berechnet `round(x/s)+z` und begrenzt den Code auf den erlaubten Bereich. Die Rückrechnung lautet `s×(q-z)`. Durch den Zero Point lässt sich die reelle Null exakt darstellen. Eine konstante Nullaktivierung benötigt eine kleine positive Mindestskala, damit keine Division durch null entsteht.

Beispiel: Für den Bereich −1 bis +3 und acht Bit ist `s=4/255≈0,015686`; der gerundete Zero Point beträgt 64. Für `x=0,7` ergibt sich der Code 109. Die Rückrechnung liefert ungefähr 0,70588. Der Unterschied ist Rundungsfehler. Außerhalb des kalibrierten Bereichs kommt zusätzlich Sättigungsfehler hinzu.

Für symmetrische Gewichte ist `z=0`. Die Implementierung nutzt bei vier Bit die Codes −7 bis +7 und bei acht Bit −127 bis +127. Damit ist der Bereich exakt symmetrisch; ein möglicher Binärcode bleibt ungenutzt. Diese Definition muss beim Vergleich mit Bibliotheken berücksichtigt werden, die −128 bis +127 verwenden.

## 4. Warum pro Kanal?

Ein Ausgabekanal kann Gewichte mit wesentlich größerem Betrag enthalten als ein anderer. Eine gemeinsame Skala richtet sich dann am größten Bereich aus. Kleine Gewichte anderer Kanäle verlieren Auflösung. Pro Ausgabekanal angepasste Skalen können diesen Fehler verringern.

Der Vorteil ist nicht kostenlos: Skalen und Zero Points benötigen Metadaten und müssen zur Ausgabekanalachse passen. Eine falsche Achse kann einen lauffähigen Tensor erzeugen und trotzdem die numerische Bedeutung zerstören. Bei einer Faltung ist die Gewichtsform `[Ausgabekanäle, Eingabekanäle, Höhe, Breite]`; die beibehaltene Quantisierungsachse ist hier null.

Das Projekt vergleicht deshalb zusätzlich eine Per-Tensor-Variante mit der Standardkonfiguration. Diese Untersuchung wird mit unveränderten FP32-Gewichten ausgeführt; sie ist keine Auswahl der besten Testkonfiguration für den späteren Produktionseinsatz.

## 5. Kalibrierung und Ausreißer

Die Observer sammeln während separater Kalibrierungsdurchläufe die Eingänge der trainierbaren Operationen. Standardmäßig werden globale Minima und Maxima verwendet. Das schützt vor beobachteter Sättigung, kann aber bei einzelnen Ausreißern viel Auflösung für seltene Werte verbrauchen.

Die alternative Perzentilpolitik verwendet eine begrenzte deterministische Stichprobe der Aktivierungen. Beim Perzentil 0,999 werden kleine Randanteile abgeschnitten. Dadurch kann die Auflösung im häufigen Wertebereich steigen, während extreme Werte abgesättigt werden. Weil die Stichprobe begrenzt ist und beim Überschreiten des Budgets ausgedünnt wird, ist sie kein exaktes Histogramm aller Aktivierungen. Diese Näherung gehört zur dokumentierten Implementierung.

Kalibrierungsbilder brauchen für die Quantisierung keine Labels. Sie müssen aber die späteren Helligkeiten, Kontraste und Merkmalsbereiche sinnvoll repräsentieren. Testbilder dürfen den Observer nicht verändern. Die Observer werden vor allen PTQ-/QAT-Auswertungen eingefroren; ihre gespeicherten Grenzwerte bleiben anschließend unverändert.

## 6. PTQ, QAT und eine faire Kontrolle

PTQ übernimmt das trainierte Float-Modell und simuliert dessen quantisierte Aktivierungen und Gewichte ohne weitere Gewichtsupdates. QAT startet beim selben Modell, führt aber zusätzliche Trainingsschritte mit quantisierten Vorwärtswerten aus.

Die Rundungsoperation besitzt fast überall keine hilfreiche Ableitung. Ein Straight-Through Estimator ersetzt sie im Rückwärtslauf durch eine Näherung. Hier wird der Gradient innerhalb des darstellbaren Bereichs durchgereicht und für abgeschnittene Werte auf null gesetzt. Ein Test vergleicht diesen Verlauf mit PyTorch. Der Code gibt nicht pauschal auch für stark gesättigte Werte einen Identitätsgradienten weiter.

Damit ein möglicher Gewinn nicht einfach durch mehr Training erklärt wird, erhält eine FP32-Kontrolle dieselbe zusätzliche Epochenzahl, Lernrate und Reihenfolge der Bilder wie QAT. Die Optimizer werden für beide zusätzlichen Trainingsphasen neu angelegt. Die Ausgangsmodelle sind Kopien desselben Basismodells; die verschiedenen Bitbreiten starten ebenfalls jeweils von diesem gemeinsamen kalibrierten Ausgangspunkt.

## 7. Die Integer-Faltung verstehen

Der Integer-Kern multipliziert zentrierte Codes:

$$a_o=\sum_i(q_{x_i}-z_x)(q_{w_{o,i}}-z_{w_o}),\qquad y_o=s_xs_{w_o}a_o+b_o.$$

Bei einer Faltung müssen Bildbereiche in dieselbe Reihenfolge gebracht werden wie die Gewichte. `unfold` erzeugt dazu die Patches. Wichtig ist die Reihenfolge beim Padding: Zuerst wird der Zero Point subtrahiert. Danach entspricht das Padding mit Null tatsächlich der reellen Null. Würde man unzentrierte Aktivierungscodes mit Code null auffüllen, stellte der Rand bei asymmetrischer Quantisierung einen falschen reellen Wert dar.

Die Referenz akkumuliert in int64. Zusätzlich berechnet sie eine konservative Schranke `Reduktionslänge × maximaler Aktivierungscodebetrag × maximaler Gewichtscodebetrag`. Die ausgewiesene INT32-Verträglichkeit betrifft den Akkumulator vor Bias. Eine reale Backend-Implementierung müsste außerdem ihre Biasdarstellung, Requantisierung und konkrete Operatorsemantik prüfen.

Tests vergleichen nicht nur Modellklassen, sondern konkrete numerische Operationen: Zufallstensoren, asymmetrische Aktivierungen, mehrere Bitbreiten, Faltungsränder und den vollständigen Klassifikator. Im aufgezeichneten Versuch bleibt der maximale Unterschied zur Fake-Quantisierung bei ungefähr 1,91×10⁻⁶ Logit-Einheiten.

## 8. Dateigröße korrekt messen

Ein FP32-Gewicht benötigt vier Bytes, ein ideal gepacktes Acht-Bit-Gewicht ein Byte und ein Vier-Bit-Gewicht ein halbes Byte. Bei einer ungeraden Zahl von Gewichten muss das letzte Byte teilweise aufgefüllt werden. Das Projekt testet solche Randfälle beim Packen und Entpacken.

Zur tatsächlichen Datei gehören zusätzlich Biaswerte, Skalen, Zero Points, Formen, Aktivierungsbereiche, JSON-Metadaten und NPZ-Containerinformationen. Die Kompression kann den Dateiumfang weiter verändern. Deshalb stehen im Ergebnis getrennte Zahlen für reine Arrays, JSON, reale Datei und FP32-Referenz. Ein theoretischer Faktor acht für Vier-Bit-Gewichte darf nicht pauschal als Faktor acht für die gesamte Anwendung ausgegeben werden.

## 9. Gemessene Ergebnisse beurteilen

FP32 erreicht im Mittel ungefähr 93,49 Prozent Genauigkeit. Vier-Bit-PTQ fällt auf etwa 91,93 Prozent; Vier-Bit-QAT erreicht im Mittel wieder 93,49 Prozent. Das ist ein Ergebnis dieses kleinen Versuchs, keine allgemeine Zusage für beliebige Netze.

Auch Recall und Precision sind zu prüfen. Vier-Bit-PTQ hat hier einen höheren Defekt-Recall bei niedrigerer Gesamtgenauigkeit. Es erzeugt also einen anderen Fehlerkompromiss. In einer echten Prüfung wären übersehene Fehler und fälschlich aussortierte Gutteile unterschiedlich zu bewerten.

Ein numerisch korrektes Integer-Ergebnis kann langsamer sein als die FP32-Basis: Die Referenz erzeugt Patches, konvertiert Datentypen, quantisiert Gewichte erneut und verwendet keine speziell optimierten Low-Bit-Kernel. Ein Beschleunigungsnachweis benötigt einen Zielprozessor, ein geeignetes Backend, denselben Eingabe- und Batch-Vertrag sowie getrennte Messungen von Vorverarbeitung, Modell und Datenübertragung.

## 10. Review-Fragen

**Was beweist die kleine Fake-/Integer-Abweichung?** Die geprüfte Referenz berechnet nahezu dieselben numerischen Operationen. Das beweist weder Modellgüte noch einen schnellen Hardwarepfad.

**Warum QAT mit eingefrorenen Aktivierungsbereichen?** So bleibt das quantisierte Ziel während der zusätzlichen Trainingsphase stabil und die Wirkung der Gewichtsadaption ist leichter einzuordnen. Aktualisierte Observer wären eine andere Trainingspolitik und müssten separat verglichen werden.

**Was wäre der nächste technische Schritt?** Reale repräsentative Kalibrierung, Auswertung nach Fehlerart und Betriebspunkt, echte Backend-Konvertierung, Prüfung unterstützter Operatoren und Messung auf dem Zielgerät. Die vorhandenen FP32-Checkpoints und gepackten Gewichte liefern dafür reproduzierbare Ausgangspunkte.
