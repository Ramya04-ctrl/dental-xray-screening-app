import json
import io
from datetime import date
from xml.sax.saxutils import escape
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf
from preprocess import preprocess
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image

@st.cache_resource
def load():
    model = tf.keras.models.load_model("dental_model.keras", compile=False)
    with open("info.json") as f:
        return model, json.load(f)

def gradcam(model, x):
    net = tf.keras.Model(model.inputs, [model.get_layer("top_activation").output, model.output])
    with tf.GradientTape() as tape:
        conv, pred = net(x)
        score = pred[:, int(tf.argmax(pred[0]))]
    grads = tape.gradient(score, conv)
    cam = tf.nn.relu(tf.reduce_sum(conv * tf.reduce_mean(grads, axis=(1, 2), keepdims=True), axis=-1))[0].numpy()
    return cv2.resize(cam / (cam.max() + 1e-8), (224, 224))

def png(img):
    return io.BytesIO(cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes())

def table(rows):
    t = Table(rows, colWidths=[150, 300])
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                           ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke)]))
    return t

def make_report(patient, classes, prob, base, overlay):
    style = getSampleStyleSheet()
    text = lambda v: Paragraph(escape(str(v)).replace("\n", "<br/>"), style["BodyText"])
    result = classes[int(prob.argmax())] if prob.max() >= 0.6 else f"Uncertain (highest: {classes[int(prob.argmax())]})"
    buf = io.BytesIO()
    SimpleDocTemplate(buf).build([
        Paragraph("Dental X-ray AI Screening Report", style["Title"]),
        Paragraph("Patient details", style["Heading2"]),
        table([[k, text(v or "-")] for k, v in patient.items()]),
        Paragraph("AI result", style["Heading2"]),
        table([["Predicted condition", text(result)]] +
              [[c, f"{p:.1%}"] for c, p in zip(classes, prob)]),
        Spacer(1, 12),
        Table([[Image(png(base), 200, 200), Image(png(overlay), 200, 200)],
               ["X-ray", "Model attention (not a marked lesion)"]]),
        Spacer(1, 12),
        text("Student prototype. This is not a medical diagnosis. The model knows only the listed "
             "conditions and cannot report healthy teeth. A dentist must confirm the result."),
        Spacer(1, 30),
        text("Dentist name and signature: ______________________"),
    ])
    return buf.getvalue()

st.title("Dental X-ray Classifier")
st.warning("Student prototype only. Not a medical diagnosis. Please consult a dentist.")
model, info = load()
st.caption(f"Classes: {', '.join(info['classes'])} | Test accuracy: {info['accuracy']:.1%}")

st.subheader("Patient details")
c1, c2 = st.columns(2)
name = c1.text_input("Patient name *")
pid = c2.text_input("Patient ID")
age = c1.number_input("Age *", min_value=1, max_value=120, value=None, step=1)
gender = c2.selectbox("Gender", ["Female", "Male", "Other"], index=None)
phone = c1.text_input("Phone number")
dentist = c2.text_input("Referring dentist")
visit = c1.date_input("Date of visit", date.today())
complaint = st.text_area("Symptoms / complaint")

file = st.file_uploader("Upload a dental X-ray", type=["png", "jpg", "jpeg"])
if file:
    gray = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        st.error("This image could not be read.")
        st.stop()
    x = preprocess(gray)[None]
    prob = model.predict(x, verbose=0)[0]
    best = int(prob.argmax())
    st.subheader(f"{info['classes'][best]} ({prob[best]:.1%} model score)")
    if prob[best] < 0.6:
        st.info("The model is not sure about this image.")
    st.bar_chart({"Condition": info["classes"], "Score": prob.tolist()}, x="Condition", y="Score")
    heat = cv2.applyColorMap(np.uint8(255 * gradcam(model, x)), cv2.COLORMAP_JET)[..., ::-1]
    base = x[0].astype(np.uint8)
    overlay = cv2.addWeighted(base, 0.6, np.ascontiguousarray(heat), 0.4, 0)
    left, right = st.columns(2)
    left.image(base, caption="X-ray")
    right.image(overlay, caption="Where the model looked")
    if name.strip() and age:
        patient = {"Name": name, "Patient ID": pid, "Age": int(age), "Gender": gender, "Phone": phone,
                   "Referring dentist": dentist, "Date of visit": visit.strftime("%d-%m-%Y"),
                   "Symptoms": complaint}
        safe = "".join(ch for ch in name if ch.isalnum()) or "patient"
        st.download_button("Download report (PDF)", make_report(patient, info["classes"], prob, base, overlay),
                           file_name=f"{safe}_dental_report.pdf", mime="application/pdf")
    else:
        st.info("Enter the patient name and age to download the report.")
