# Ordprediktion och stavningskorrigering för engelsk text

Skriv i textfältet för att se upp till fem klickbara förslag. Efter ett mellanslag visas förslag på nästa ord. Medan du skriver visas kompletteringar av ordet. En asterisk markerar ett stavningsförslag. När du klickar infogas ordet och ett efterföljande mellanslag.

## Kör projektet

Kör kommandona från projektmappen med Python 3 och Tkinter.

```sh
python3 gui.py
```

På projektets Mac verifierades GUI:t med `/opt/homebrew/bin/python3.13 gui.py`.

Den sparade modellen finns i `ngram_model.txt`. Återskapa den vid behov med `python3 ngram_trainer.py`.

Kör den reproducerbara evalueringen.

```sh
python3 evaluate.py
```

Skriptet tränar och laddar en modell från en temporär fil och skriver ut urvalsstorlekar, träffsäkerhet och inmatningsbesparing.

Återskapa jämförelsen av interpolationsvikter på valideringsdatan.

```sh
python3 evaluate.py --compare-weights
```

## Metoder

- **N-gram för prediktion och komplettering.** `load_segments()` i `ngram_trainer.py` delar den engelska e-posttexten vid blankrader och tokeniserar ord och vissa skiljetecken. `NgramTrainer` räknar unigram, bigram och trigram och återställer kontexten vid segmentgränser. `predictor.py` summerar trigram-, bigram- och unigramvärdena med vikterna 0,50, 0,35 och 0,15. Ett n-gram som saknas bidrar med noll. Summan används som rangordningspoäng. Vid komplettering måste förslaget börja med det inskrivna prefixet.
- **Stavningskorrigering med Levenshtein-avstånd.** `Spelling_corrector.py` söker alternativa kompletteringar från fyra inskrivna tecken när den vanliga prediktorn saknar prefixträffar. Den jämför det inskrivna prefixet med början på ord i vokabulären och tillåter ett editsteg vid fyra tecken och upp till två vid längre prefix. Upp till 30 kandidater tas vidare, sorterade på editavstånd och därefter alfabetiskt. Stavningslikheten får vikten 0,60 och den normaliserade kontextpoängen vikten 0,40 i den slutliga rangordningen.

## Evalueringsupplägg

Träningen använder Enron Sent-filerna 00–04, valideringen använder 05 och sluttestet använder 07–09. Identiska tokeniserade segment tas bort från validering och test om de redan har förekommit i en tidigare delmängd eller inom samma delmängd. Modellens inställningar är desamma som i GUI:t. Valideringskörningen kontrollerar upplägget med 200 ord och 160 stavfel. Sluttestet omfattar 1 000 ord i vanlig text och 600 syntetiska stavfel.

Skriptet väljer ordpositioner reproducerbart och ger varje metod samma indata och facit. Vid nästa-ord-prediktion får modellen bara den föregående kontexten. Vid komplettering får den också det påbörjade ordet, och varje prefixmått räknas på ord som är längre än prefixet. Top-1 och Top-5 anger andelen fall där facit ligger först respektive bland de fem förslagen. Ord utanför modellens vokabulär räknas med.

I det syntetiska stavningstestet får modellen hela den felstavade formen i det pågående ordet. Testet innehåller 150 vardera av substitution, borttagning, insättning och omkastning av två intilliggande tecken. Teckenpositionen samplas, och insättning och substitution använder grannar på samma tangentbordsrad. Sex handgjorda exempel redovisas också. På vanlig text räknas andelen målpositioner där minst ett felaktigt rättningsförslag visas under inskrivningen.

Inmatningsbesparingen gäller vanlig text. Baslinjen är att skriva hela ordet och ett mellanslag. Simuleringen väljer första tillfället då rätt ord kan infogas från någon av de fem knapparna, med ett klick som en inmatning. Måttet förutsätter att användaren kontrollerar varje förslagslista.

### Val av interpolationsvikter

Viktjämförelsen använder 1 000 ord från valideringsfilen och samma urval för samtliga nio kombinationer. De 960 ord som är längre än en bokstav ingår också i prefixmätningen.

| Vikter för trigram / bigram / unigram | Nästa ord Top‑5 | Prefix 1 Top‑5 |
|---|---:|---:|
| **0,50 / 0,35 / 0,15** | **34,3 %** | **60,0 %** |
| 0,75 / 0,20 / 0,05 | 33,2 % | 59,7 % |
| 0,60 / 0,30 / 0,10 | 33,8 % | 60,0 % |
| 0,40 / 0,40 / 0,20 | 34,3 % | 60,2 % |
| 0,30 / 0,50 / 0,20 | 34,2 % | 60,2 % |
| 0,20 / 0,45 / 0,35 | 33,8 % | 59,6 % |
| 0,10 / 0,45 / 0,45 | 32,6 % | 58,9 % |
| 0,00 / 0,65 / 0,35 | 31,0 % | 57,4 % |
| 0,00 / 0,00 / 1,00 | 16,2 % | 41,7 % |

Vi behöll 0,50 / 0,35 / 0,15 eftersom kombinationen delade bästa Top‑5 för nästa ord och gav 576 av 960 träffar efter en bokstav. De bästa provade kombinationerna för en bokstav gav 578 träffar. Resultaten gäller de undersökta vikterna på det här valideringsurvalet.

## Resultat på sluttestet

| Metod | Nästa ord Top-1 / Top-5 (n = 1 000) | Prefix 1 Top-5 (n = 943) | Prefix 2 Top-5 (n = 772) | Prefix 3 Top-5 (n = 597) | Sparade inmatningar | Stavfel Top-1 / Top-5 (n = 600) |
|---|---:|---:|---:|---:|---:|---:|
| Unigram | 4,5 % / 14,2 % | 42,5 % | 55,4 % | 74,0 % | 43,4 % | 3,3 % / 3,8 % |
| N-gram | 17,7 % / 33,3 % | 57,5 % | 70,2 % | 79,6 % | 52,2 % | 3,5 % / 3,8 % |
| N-gram med stavningskorrigering | 17,7 % / 33,3 % | 57,5 % | 70,2 % | 79,6 % | 52,2 % | 62,2 % / 77,2 % |

### Diskussion

N-gramkontexten gav störst skillnad tidigt i ordet. Efter en bokstav ökade Top-5 från 42,5 % till 57,5 %. Efter tre bokstäver var skillnaden mindre, då själva prefixet redan begränsar vilka ord som kan föreslås.

Stavningskorrigeringen föreslog rättningar för 502 av de 600 syntetiska felen. Facit låg bland de fem förslagen i 89,3 % av insättningarna och 65,3 % av omkastningarna. I vanlig text visades minst ett felaktigt rättningsförslag under inskrivningen av 38 av 1 000 ord.

Bland de sex handgjorda fallen kom `know`, `tomorrow` och `project` först efter `knwo`, `tomorow` respektive `prohect`. För `comming` och `from` tog vanliga prefixträffar företräde. `teh` ligger under gränsen på fyra tecken. Andelen träffar på syntetiska fel beskriver det här urvalet av enstaka redigeringar i engelsk företagsmejltext. De handgjorda exemplen visar några beteenden som den totalsiffran döljer.

## Muntlig demo

1. Skriv `please let me ` med ett avslutande mellanslag för att visa nästa-ord-prediktion.
2. Skriv `kn` för att visa hur listan uppdateras vid komplettering.
3. Fortsätt till `knwo`. Klicka på `know *` och visa hur det påbörjade ordet ersätts.
