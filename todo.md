# Att-göra-lista för betyg A (7–8 poäng)

Mål: Uppfylla alla kriterier för **Metod/implementation (2p)**, **Evaluering (2p)**, **Rapport (2p)** och **Muntlig presentation (2p)**.

---

## 1. Metod & implementation (Mål: 2 poäng)

### 1.1 Fixa meddelandegränser vid inläsning och träning
- [ ] Uppdatera `load_sms_collection` i `ImportData.py` så varje SMS hålls separat (t.ex. en lista av meddelanden eller start-/sluttoken `<s>` och `</s>` runt varje SMS).
- [ ] Uppdatera träningen i `ngram_trainer.py` så `last_index = -1` och `last_last_index = -1` återställs mellan varje SMS (så falska n-gram inte skapas mellan slutet på ett SMS och början på nästa).
- [ ] Lägg till ett enhetstest i `test.py` som verifierar att sista ordet i SMS 1 inte bildar bigram/trigram med första ordet i SMS 2.

### 1.2 Säkra matematiskt korrekt sannolikhetsfördelning
- [ ] Se till att sannolikheten för okända ord (`lambda_unknown`) och linjär interpolation hanteras konsekvent även vid beräkning av entropi/perplexitet.
- [ ] Kontrollera att sannolikheterna över vokabulären + `<UNK>` summerar till `1.0` när `prefix == ""`.

### 1.3 Implementera minst en andra lösningsmetod för jämförelse
- [ ] Välj och implementera en andra metod utöver linjär interpolation (t.ex. **Stupid Backoff**, **Add-k / Laplace smoothing** eller **4-gram-modell**).
- [ ] Gör det enkelt att köra och välja vilken metod/ordning (unigram, bigram, trigram, alternativ metod) som används i prediktorn.
- [ ] Testa även `keep_label="ham"` mot `ham + spam` som en jämförbar metodvariant.

---

## 2. Evaluering (Mål: 2 poäng)

### 2.1 Dela upp datasetet korrekt (`SMSSpamCollection`)
- [ ] Skapa en reproducerbar split (med fast `random.seed`) i **träningsdata** (t.ex. 80 %), **valideringsdata** (10 %) och **testdata** (10 %).
- [ ] Säkerställ att testdatan aldrig används under träning eller när vikter ($\lambda$) väljs.

### 2.2 Implementera kvantitativa evalueringsmått
- [ ] Implementera beräkning av **entropi och perplexitet** på testdatan (inspirerat av föreläsarens `BigramTester.compute_entropy_cumulatively`).
- [ ] Implementera **Top-1**, **Top-3** och **Top-5 accuracy** för nästa-ord-prediktion på testdatan.
- [ ] Implementera evaluering för **prefix-autofill** (t.ex. accuracy efter 1, 2 och 3 bokstäver eller genomsnittligt antal sparade tangenttryckningar / keystroke savings).

### 2.3 Kör experiment & optimera parametrar
- [ ] Testa olika $\lambda$-vikter på **valideringsdatan** (t.ex. enkel grid search) och spara de bästa vikterna.
- [ ] Kör en slutlig utvärdering på **testdatan** och skriv ut en tydlig jämförelsetabell för:
  - [ ] Unigram-baseline
  - [ ] Bigram + unigram
  - [ ] Trigram + bigram + unigram (linjär interpolation)
  - [ ] Den andra lösningsmetoden (t.ex. Backoff / Add-k / 4-gram)
  - [ ] `ham`-filtrerad data vs hela `SMSSpamCollection`

---

## 3. Muntlig presentation & demo (Mål: 2 poäng)

### 3.1 Förbered en stabil live-demo
- [ ] Säkerställ att interaktiva terminaldemon i `test.py` fungerar smidigt utan fördröjning med `/opt/homebrew/bin/python3.13 test.py`.
- [ ] Lägg gärna till ett enkelt sätt i demon att visa två metoder sida vid sida på samma inmatning (t.ex. ren bigram vs trigram med interpolation).
- [ ] Förbered 2–3 konkreta testmeningar som tydligt visar skillnad på kontext, trigram och prefix-autofill (t.ex. `"i want "` → `"i want t"` → `"i want to"`).

### 3.2 Strukturera presentationen
- [ ] Förbered kort problemformulering (nästa-ord-prediktion och prefix-autofill för SMS).
- [ ] Förklara kort hur linjär interpolation och den andra metoden fungerar på en nivå som kurskamraterna lätt hänger med i.
- [ ] Visa upp utvalda evalueringssiffror (t.ex. 1 tabell med perplexitet och Top-5 accuracy).
- [ ] Öva på presentationen så ni håller tiden med marginal inklusive live-demon.

---

## 4. Rapport (Mål: 2 poäng)

### 4.1 Struktur & språk
- [ ] Problembeskrivning och mål (varför nästa-ord-prediktion / autofill).
- [ ] Data och förbehandling (beskriv `SMSSpamCollection`, borttagning av `ham`/`spam`-taggar, tokenisering, train/val/test-split och meddelandegränser).
- [ ] Metodbeskrivning med korrekt språkteknologisk terminologi (unigram, bigram, trigram, linjär interpolation, smoothing/backoff, entropi/perplexitet).
- [ ] Resultatsektion med tydliga tabeller från era körningar (perplexitet, Top-1/Top-5 accuracy, prefix-autofill).
- [ ] Konsekvent språk, stavning och stil genom hela rapporten.

### 4.2 Diskussion om resultaten (krävs för 2 poäng)
- [ ] Analysera varför trigram + interpolation slår (eller inte slår) bigram och er andra metod (t.ex. dataglesshet / unseen trigrams).
- [ ] Diskutera hur $\lambda$-vikterna påverkar resultatet och vad valideringsdatan visade.
- [ ] Diskutera datasetets påverkan (`SMSSpamCollection`, talspråk/SMS-förkortningar som `u`, `2`, `pls`, samt skillnaden mellan `ham` och `ham + spam`).
- [ ] Reflektera över begränsningar (t.ex. kontextfönster på bara 2 föregående ord, out-of-vocabulary-ord) och möjliga framtida förbättringar.
