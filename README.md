# Network anomaly detection (NSL-KDD)

Binær klassifikation (normal / angreb) af netværksforbindelser med et DNN i Keras, et supplerende autoencoder-eksperiment og en lille webserver (ONNX + FastAPI).

Data: https://www.kaggle.com/datasets/anushonkar/network-anamoly-detection
Læg `Train.txt` og `Test.txt` i `data/raw/`.

## Kørsel

Kræver Python 3.12. Kør fra projektets rodmappe:

```bash
python -m venv .venv
source .venv/bin/activate        # fish: source .venv/bin/activate.fish
pip install -r requirements.txt -r requirements-web.txt

python src/prepare.py            # forbehandling, gemmer data/processed/
python src/evaluate.py           # evaluering af DNN, tal og figurer i reports/
python src/autoencoder.py        # eksperiment 2: autoencoder
python -m uvicorn web.app:app    # webserver på http://127.0.0.1:8000
```

`models/nslkdd_dnn.keras` er allerede trænet og ligger i repoet. `python src/train.py` træner DNN'et igen og **overskriver** den fil. Kør kun scriptet, hvis modellen skal trænes om. Træningen er ikke seedet, så tallene bliver lidt anderledes.

## Resultater (testsættet, threshold 0,5)

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| DNN (122-64-32-1) | 79,1 % | 69,2 % | 0,868 |
| Autoencoder (threshold = 95-percentil af normal validerings-trafik) | ca. 87 % | ca. 83 % | |

Autoencoderens tal varierer lidt fra kørsel til kørsel. Se rapporten for en diskussion, bl.a. af at thresholdet er sammenlignet på testsættet.

## Webserver (ONNX + FastAPI)

Modellen er eksporteret til ONNX og serveres med FastAPI og ONNX Runtime. Serveren tager én række fra `Test.txt`, genskaber den samme forbehandling som under træning (one-hot og skalering fra `preprocessing.joblib`) og returnerer sandsynligheden for angreb.

### Krav

Disse filer skal findes (kør `python src/prepare.py` først, hvis `data/processed/` mangler):

```
data/processed/preprocessing.joblib
models/nslkdd_dnn.onnx
web/app.py
web/index.html
```

### Opsætning og start

Kør fra projektets rodmappe, med virtuelt miljø aktivt:

```bash
pip install -r requirements.txt -r requirements-web.txt
python -m uvicorn web.app:app
```

Åbn http://127.0.0.1:8000, indsæt en række fra `data/raw/Test.txt`, og klik på **Klassificér**.

Brug `python -m uvicorn` og ikke bare `uvicorn`, så serveren sikkert kører med det virtuelle miljøs Python og ikke en systeminstallation.

### Eksportér modellen til ONNX (kun hvis `.onnx`-filen mangler)

```bash
python src/export_onnx.py
```

Scriptet sammenligner også Keras og ONNX på hele testsættet; forskellen er højst ca. 4 · 10⁻⁷.

### API

`POST /predict`

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"line\": \"$(sed -n '1p' data/raw/Test.txt)\"}"
```

Svar:

```json
{"p_attack": 1.0, "prediction": "attack"}
```

`prediction` er `attack`, hvis `p_attack` er mindst 0,5. Ugyldige rækker (for få værdier eller ukendt kategori) giver status 422 med en fejlbesked.

### Eksempler fra Test.txt

- Linje 1: angreb, som modellen opdager
- Linje 5: angrebet `mscan`, som modellen overser

### Begrænsninger

- Serveren bruger DNN-modellen. Autoencoderen er kun et eksperiment og serveres ikke.
- Modellen er trænet på simuleret data fra 1998 og er ikke egnet til rigtig overvågning af netværkstrafik.
- Input skal være en færdig NSL-KDD-række. Serveren udregner ikke selv features som `count` eller `dst_host_srv_count` ud fra rå pakker.