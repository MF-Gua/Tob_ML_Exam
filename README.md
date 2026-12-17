Network anomaly detection (NSL-KDD)

Binær klassifikation (normal / angreb) med et DNN i Keras.

Data: https://www.kaggle.com/datasets/anushonkar/network-anamoly-detection Læg Train.txt og Test.txt i data/raw/.

bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/prepare.py
python src/train.py
python src/evaluate.py   # tal og figurer i reports/

Testresultat: accuracy 79,1 %, recall 69,2 %, ROC-AUC 0,868. Træningen er ikke seedet, så en ny kørsel giver lidt andre tal.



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

Kør fra projektets rodmappe:

```bash
pip install -r requirements-web.txt
uvicorn web.app:app
```

Åbn http://127.0.0.1:8000, indsæt en række fra `data/raw/Test.txt`, og klik på **Klassificér**.

Hvis installationen giver versionskonflikter, er disse pakker nok til at køre serveren:

```bash
pip install fastapi uvicorn onnxruntime joblib numpy scikit-learn
```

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
{"p_attack": 0.98, "prediction": "attack"}
```

`prediction` er `attack`, hvis `p_attack` er mindst 0,5. Ugyldige rækker (for få værdier eller ukendt kategori) giver status 422 med en fejlbesked.

### Eksempler fra Test.txt

- Linje 1: angreb, som modellen opdager
- Linje 5: angrebet `mscan`, som modellen overser

### Begrænsninger

- Serveren bruger DNN-modellen. Autoencoderen er kun et eksperiment og serveres ikke.
- Modellen er trænet på data fra 1998 og er ikke egnet til rigtig overvågning af netværkstrafik.
- Input skal være en færdig NSL-KDD-række. Serveren udregner ikke selv features som `count` eller `dst_host_srv_count` ud fra rå pakker.