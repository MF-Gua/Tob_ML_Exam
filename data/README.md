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