wilmerhedstrom@MacBook-Pro-2020---Wilmer projekt % /opt/homebrew/bin/python3.13 evaluate.py 

=== Validering ===
Ord utanför vokabulären i vanlig text: 7/200

Unigram
  Klart med 200/200 ord
  Nästa ord Top-1/Top-5: 3.5% / 18.5% (n=200)
  Prefix 1 Top-1/Top-5: 14.9% / 43.8% (n=194)
  Prefix 2 Top-1/Top-5: 26.8% / 57.3% (n=157)
  Prefix 3 Top-1/Top-5: 40.0% / 72.0% (n=125)
  Sparade inmatningar: 576/1193 (48.3%)
  Ord med felaktiga rättningsförslag: 0/200
  Testar 160 stavfel
    substitution   0.0% / 0.0% (n=40)
    deletion       12.5% / 15.0% (n=40)
    insertion      0.0% / 0.0% (n=40)
    transposition  0.0% / 0.0% (n=40)
  Alla stavfel Top-1/Top-5: 3.1% / 3.8% (n=160)
  Rättningsförslag på 0/160 stavfel

N-gram
  Klart med 200/200 ord
  Nästa ord Top-1/Top-5: 15.5% / 30.0% (n=200)
  Prefix 1 Top-1/Top-5: 35.6% / 59.3% (n=194)
  Prefix 2 Top-1/Top-5: 45.2% / 69.4% (n=157)
  Prefix 3 Top-1/Top-5: 55.2% / 76.0% (n=125)
  Sparade inmatningar: 657/1193 (55.1%)
  Ord med felaktiga rättningsförslag: 0/200
  Testar 160 stavfel
    substitution   0.0% / 0.0% (n=40)
    deletion       15.0% / 15.0% (n=40)
    insertion      0.0% / 0.0% (n=40)
    transposition  0.0% / 0.0% (n=40)
  Alla stavfel Top-1/Top-5: 3.8% / 3.8% (n=160)
  Rättningsförslag på 0/160 stavfel

N-gram + rättning
  Klart med 200/200 ord
  Nästa ord Top-1/Top-5: 15.5% / 30.0% (n=200)
  Prefix 1 Top-1/Top-5: 35.6% / 59.3% (n=194)
  Prefix 2 Top-1/Top-5: 45.2% / 69.4% (n=157)
  Prefix 3 Top-1/Top-5: 55.2% / 76.0% (n=125)
  Sparade inmatningar: 657/1193 (55.1%)
  Ord med felaktiga rättningsförslag: 6/200
  Testar 160 stavfel
    substitution   62.5% / 97.5% (n=40)
    deletion       60.0% / 80.0% (n=40)
    insertion      70.0% / 87.5% (n=40)
    transposition  47.5% / 62.5% (n=40)
  Alla stavfel Top-1/Top-5: 60.0% / 81.9% (n=160)
  Rättningsförslag på 143/160 stavfel

=== Test ===
Ord utanför vokabulären i vanlig text: 42/1000

Unigram
  Klart med 200/1000 ord
  Klart med 400/1000 ord
  Klart med 600/1000 ord
  Klart med 800/1000 ord
  Klart med 1000/1000 ord
  Nästa ord Top-1/Top-5: 4.5% / 14.2% (n=1000)
  Prefix 1 Top-1/Top-5: 16.9% / 42.5% (n=943)
  Prefix 2 Top-1/Top-5: 32.0% / 55.4% (n=772)
  Prefix 3 Top-1/Top-5: 45.1% / 74.0% (n=597)
  Sparade inmatningar: 2448/5644 (43.4%)
  Ord med felaktiga rättningsförslag: 0/1000
  Testar 600 stavfel
    substitution   0.0% / 0.0% (n=150)
    deletion       13.3% / 15.3% (n=150)
    insertion      0.0% / 0.0% (n=150)
    transposition  0.0% / 0.0% (n=150)
  Alla stavfel Top-1/Top-5: 3.3% / 3.8% (n=600)
  Rättningsförslag på 0/600 stavfel

N-gram
  Klart med 200/1000 ord
  Klart med 400/1000 ord
  Klart med 600/1000 ord
  Klart med 800/1000 ord
  Klart med 1000/1000 ord
  Nästa ord Top-1/Top-5: 17.7% / 33.3% (n=1000)
  Prefix 1 Top-1/Top-5: 34.6% / 57.5% (n=943)
  Prefix 2 Top-1/Top-5: 46.1% / 70.2% (n=772)
  Prefix 3 Top-1/Top-5: 57.3% / 79.6% (n=597)
  Sparade inmatningar: 2944/5644 (52.2%)
  Ord med felaktiga rättningsförslag: 0/1000
  Testar 600 stavfel
    substitution   0.0% / 0.0% (n=150)
    deletion       14.0% / 15.3% (n=150)
    insertion      0.0% / 0.0% (n=150)
    transposition  0.0% / 0.0% (n=150)
  Alla stavfel Top-1/Top-5: 3.5% / 3.8% (n=600)
  Rättningsförslag på 0/600 stavfel

N-gram + rättning
  Klart med 200/1000 ord
  Klart med 400/1000 ord
  Klart med 600/1000 ord
  Klart med 800/1000 ord
  Klart med 1000/1000 ord
  Nästa ord Top-1/Top-5: 17.7% / 33.3% (n=1000)
  Prefix 1 Top-1/Top-5: 34.6% / 57.5% (n=943)
  Prefix 2 Top-1/Top-5: 46.1% / 70.2% (n=772)
  Prefix 3 Top-1/Top-5: 57.3% / 79.6% (n=597)
  Sparade inmatningar: 2944/5644 (52.2%)
  Ord med felaktiga rättningsförslag: 38/1000
  Testar 600 stavfel
    substitution   70.7% / 84.7% (n=150)
    deletion       51.3% / 69.3% (n=150)
    insertion      70.0% / 89.3% (n=150)
    transposition  56.7% / 65.3% (n=150)
  Alla stavfel Top-1/Top-5: 62.2% / 77.2% (n=600)
  Rättningsförslag på 502/600 stavfel

=== Handgjorda stavexempel ===
Unigram              0.0% / 0.0% (n=6)
N-gram               0.0% / 0.0% (n=6)
N-gram + rättning    50.0% / 50.0% (n=6)
'please let me knwo' → 'know': ['know', 'knowing', 'knowledge', 'knows', 'known']
'see you tomorow' → 'tomorrow': ['tomorrow', "tomorrow's", 'tomorrows', 'tommorow', 'tomorrowl']
'thank you for comming' → 'coming': ['comming']
'we can discuss the prohect' → 'project': ['project', 'projects', 'protection', 'projected', 'protected']
'please fill out the from' → 'form': ['from', 'fromform', 'fromjune']
'please close teh' → 'the': ['teh']
wilmerhedstrom@MacBook-Pro-2020---Wilmer projekt % 