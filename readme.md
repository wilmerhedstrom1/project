# Starta ordprediktorn

Du behöver Python 3 med Tkinter. Inga extra pip-paket behövs. Öppna en terminal i projektmappen där `gui.py` ligger och kör:

```sh
python3 gui.py
```

Den tränade modellen (`ngram_model.txt`) ingår i projektet. 

**Om ngram_model.txt saknas** behöver man först träna modellen. Låt mappen `enronsent` ligga kvar i projektmappen och kör följande kommandon i ordning:

```sh
python3 ngram_trainer.py
python3 gui.py
```

