# Språkmodell för nästa-ord-prediktion och prefix-autofill (Enron Sent)

Projektet bygger en n-gramsbaserad språkmodell (unigram, bigram och trigram) tränad på mejlkorpuset **Enron Sent** (`enronsent/`), med stöd för två sannolikhetsmetoder (**linjär interpolation** och **Laplace / Add-k smoothing**), interaktiv terminaldemo och kvantitativ evaluering.

---

## 1. Vad som har gjorts (projektets filer)

- **`ImportData.py` (`TextDataLoader`)**
  - Läser Enron-textfiler (`enronsent00`–`enronsent44`, hoppar över `README.txt` och dolda filer) och konverterar till gemener.
  - Tokeniserar ord (inklusive apostrofer/bindestreck) och skiljetecken (`" . , ! ? ;`) med samma regex som föreläsarens kod: `[\w'-]+|[\".,!?;]`.
  - Delar upp texten i separata stycken/meddelanden med `process_segments()` så att ord i slutet av ett mejl/stycke inte kopplas ihop med början på nästa.

- **`ngram_trainer.py` (`BigramTrainer`, `TrigramTrainer`, `train_model`)**
  - Behåller föreläsarens klass och metoder i `BigramTrainer` (`process_files`, `process_token`, `stats`) och utökar den i `TrigramTrainer` för att även räkna trigram.
  - Återställer kontexten (`last_index = -1`, `last_last_index = -1`) mellan varje segment via `reset_context()` och `process_segments()`.
  - Sparar tränad modell i `ngram_model.txt` (unigram-frekvenser + log-sannolikheter för bigram och trigram).

- **`generator.py` (`Generator`)**
  - Laddar `ngram_model.txt` (eller direkt från en tränare i minnet) och räknar ut sannolikheter för både **linjär interpolation** och **Laplace / Add-k smoothing**.
  - Säkerställer matematiskt korrekt sannolikhetsfördelning ($\sum_{w \in V} P(w \mid h) + P(\text{UNK} \mid h) = 1.0$) i båda metoderna.
  - Stödjer både **nästa-ord-prediktion** (när indatan slutar med mellanslag/skiljetecken) och **prefix-autofill** (när användaren börjat skriva ett ord, med realtidsnormalisering över matchande ord).

- **`gui.py` (`launch_gui`)**
  - Enkel Tkinter-app med ett textfält och 5 klickbara förslagsknappar som uppdateras i realtid medan man skriver.

- **`evaluate.py` (Evaluering & parameteroptimering)**
  - Delar upp `enronsent/enronsent00` reproducerbart (`seed=42`) i **80 % träning**, **10 % validering** och **10 % test**.
  - Optimerar $\lambda$-vikter (linjär interpolation) och $k$-värde (Laplace / Add-$k$) på **valideringsdatan**.
  - Utvärderar alla modeller på **osedd testdata** med **entropi**, **perplexitet**, **Top-1 / Top-3 / Top-5 accuracy** samt **prefix-autofill** (1, 2, 3 tecken + sparade tangenttryckningar).

---

## 2. Hur det fungerar

### Hantering av kontext och meddelandegränser
Vid träning delas texterna upp på blankrader i `process_segments()`. Före varje segment nollställs historiken så att falska bigram/trigram inte bildas mellan två separata stycken eller mejl.

### Metod 1: Linjär interpolation (med backoff för osedda kontexter)
För ett känt ord $w \in V$ beräknas:
$$P_{\text{interp}}(w \mid w_{i-2}, w_{i-1}) = (1 - \lambda_{\text{unk}}) \cdot \big(\lambda_3 P_{\text{tri}}(w \mid w_{i-2}, w_{i-1}) + \lambda_2 P_{\text{bi}}(w \mid w_{i-1}) + \lambda_1 P_{\text{uni}}(w)\big)$$
och för okända ord gäller $P(\text{UNK}) = \lambda_{\text{unk}}$ (`0.000001`). Om ett trigram aldrig setts faller trigram-delen tillbaka på $P_{\text{bi}}$, och om ett bigram aldrig setts faller bigram-delen tillbaka på $P_{\text{uni}}$.

### Metod 2: Laplace / Add-$k$ smoothing
$$P_{\text{lap}}(w \mid h) = \frac{\text{count}(h, w) + k}{\text{count}(h) + k \cdot (|V| + 1)}$$
där $|V| + 1$ inkluderar okända ord (`<UNK>`). `k=1.0` motsvarar klassisk Laplace-utjämning, och mindre värden som `k=0.001` ger Add-$k$ smoothing.

### Prefix-autofill
- Slutar texten med mellanslag eller skiljetecken (`"please let me "`) rankas nästa ord direkt.
- Slutar texten mitt i ett ord (`"please let me k"`) filtreras vokabulären på ord som börjar med prefixet (`"k"`), och sannolikheterna normaliseras om över de matchande orden så att värdena uppdateras i realtid för varje ny bokstav.

### Uppmätta resultat (`enronsent/enronsent00`, 80/10/10-split)
- Valideringsoptimering gav bästa vikter $\lambda = (0.50, 0.35, 0.15)$ och bästa Add-$k$ värde $k = 0.001$.
- På testmängden (1 296 segment, 38 047 tokens):
  - **Unigram Baseline:** Perplexitet `1029.48`, Top-1 `4.1%`, Top-5 `13.5%`
  - **Bigram + Unigram:** Perplexitet `186.37`, Top-1 `13.1%`, Top-5 `29.8%`
  - **Trigram Interpolation (bäst):** Perplexitet `78.42`, Top-1 `26.1%`, Top-5 `41.9%`, Keystroke savings `44.1%`
  - **Laplace Trigram (`k=1`):** Perplexitet `7685.74`, Top-1 `24.9%`, Top-5 `38.4%`, Keystroke savings `40.1%`
  - **Add-$k$ Trigram (`k=0.001`):** Perplexitet `443.21`, Top-1 `24.9%`, Top-5 `38.4%`, Keystroke savings `40.1%`

---

## 3. Hur man använder det

Kör kommandona från projektmappen (`/Users/wilmerhedstrom/Desktop/CV/projekt`):

### Träna modellen (skapar `ngram_model.txt`)
```zsh
/opt/homebrew/bin/python3.13 ngram_trainer.py
```

### Kör kvantitativ evaluering (validering + testtabeller)
```zsh
/opt/homebrew/bin/python3.13 evaluate.py
```

### Starta den enkla GUI-appen
```zsh
/opt/homebrew/bin/python3.13 gui.py
```
