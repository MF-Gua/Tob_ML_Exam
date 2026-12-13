"""Eksportér Keras-modellen til ONNX og tjek, at de to giver samme resultat.

Kør fra projekt-roden:  python src/export_onnx.py
"""
import numpy as np
import onnxruntime as ort
import tensorflow as tf

model = tf.keras.models.load_model("models/nslkdd_dnn.keras")

X = np.load("data/processed/X_test.npy")
model(X[:1])  # en Sequential-model skal kaldes én gang før eksport
model.export("models/nslkdd_dnn.onnx", format="onnx")
session = ort.InferenceSession("models/nslkdd_dnn.onnx")
p_onnx = session.run(None, {session.get_inputs()[0].name: X})[0].ravel()
p_keras = model.predict(X, batch_size=1024, verbose=0).ravel()
print(f"største forskel Keras/ONNX på {len(X)} rækker: {np.abs(p_onnx - p_keras).max():.2e}")
