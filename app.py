import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from io import BytesIO
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Pneumonia Detection",
    page_icon="🩻",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f7f9fc;
}

.title {
    font-size: 42px;
    font-weight: 700;
    color: #1f3c88;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #555;
    font-size: 18px;
    margin-bottom: 30px;
}

.disclaimer {
    background-color: #fff3cd;
    padding: 15px;
    border-radius: 10px;
    color: #664d03;
    margin-top: 25px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        "pneumonia_model.keras"
    )

    return model


model = load_model()


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="title">🩻 AI-Based Pneumonia Detection</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Upload a chest X-ray image to receive an AI-assisted pneumonia screening result.'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🩺 About the System")

    st.write(
        """
        This application uses a deep learning model based on
        EfficientNetB0 to analyze chest X-ray images.
        """
    )

    st.write("### Features")

    st.write("✔ Pneumonia Detection")
    st.write("✔ AI Confidence Score")
    st.write("✔ AI Severity Estimation")
    st.write("✔ Prediction Probability")
    st.write("✔ PDF Report Generation")

    st.warning(
        "This application is intended for educational and research "
        "purposes only. It is not a substitute for professional "
        "medical diagnosis."
    )


# ============================================================
# FILE UPLOAD
# ============================================================

uploaded_file = st.file_uploader(
    "📤 Upload a Chest X-ray Image",
    type=["jpg", "jpeg", "png"]
)


# ============================================================
# MAIN PROCESSING
# ============================================================

if uploaded_file is not None:

    # ========================================================
    # LOAD IMAGE
    # ========================================================

    image = Image.open(
        uploaded_file
    ).convert("RGB")


    # ========================================================
    # CREATE TWO COLUMNS
    # ========================================================

    col1, col2 = st.columns(
        [1, 1]
    )


    # ========================================================
    # DISPLAY IMAGE
    # ========================================================

    with col1:

        st.subheader(
            "🩻 Uploaded X-ray"
        )

        st.image(
            image,
            caption="Chest X-ray",
            use_container_width=True
        )


    # ========================================================
    # PREPROCESS IMAGE
    # ========================================================

    img = image.resize(
        (224, 224)
    )

    img_array = np.array(
        img
    )

    img_array = img_array.astype(
        "float32"
    )

    # IMPORTANT:
    # Do NOT divide by 255 here.
    #
    # EfficientNetB0 preprocessing is already handled
    # internally by the TensorFlow/Keras EfficientNet model.

    img_array = np.expand_dims(
        img_array,
        axis=0
    )


    # ========================================================
    # MODEL PREDICTION
    # ========================================================

    prediction = model.predict(
        img_array,
        verbose=0
    )[0][0]


    # Convert model output to probability

    pneumonia_probability = float(
        prediction
    )

    normal_probability = (
        1.0 - pneumonia_probability
    )


    # ========================================================
    # CLASSIFICATION
    # ========================================================

    if pneumonia_probability >= 0.5:

        result = "PNEUMONIA"

        confidence = (
            pneumonia_probability * 100
        )

    else:

        result = "NORMAL"

        confidence = (
            normal_probability * 100
        )


    # ========================================================
    # AI SEVERITY ESTIMATION
    # ========================================================

    if result == "NORMAL":

        severity = (
            "No Significant Pneumonia Detected"
        )

        severity_description = (
            "The AI model predicts the X-ray as normal. "
            "No strong pneumonia-related pattern was detected "
            "by the model."
        )

    else:

        if pneumonia_probability < 0.65:

            severity = "Mild"

            severity_description = (
                "The AI model detects pneumonia-related patterns "
                "with relatively low-to-moderate probability."
            )

        elif pneumonia_probability < 0.85:

            severity = "Moderate"

            severity_description = (
                "The AI model detects pneumonia-related patterns "
                "with moderate prediction probability."
            )

        else:

            severity = "High"

            severity_description = (
                "The AI model detects strong pneumonia-related "
                "patterns with high prediction probability."
            )


    # ========================================================
    # DISPLAY AI RESULT
    # ========================================================

    with col2:

        st.subheader(
            "🔬 AI Analysis Result"
        )


        if result == "PNEUMONIA":

            st.error(
                "⚠️ Pneumonia Detected"
            )

        else:

            st.success(
                "✅ Normal X-ray"
            )


        # Confidence

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )


        # Severity

        st.metric(
            "AI Severity Estimation",
            severity
        )


        # Confidence progress bar

        st.progress(
            min(
                int(confidence),
                100
            )
        )


        st.write(
            severity_description
        )


    # ========================================================
    # PROBABILITY DETAILS
    # ========================================================

    st.markdown("---")

    st.subheader(
        "📊 Prediction Probability"
    )


    probability_col1, probability_col2 = st.columns(
        [1, 1]
    )


    with probability_col1:

        st.metric(
            "🟢 Normal Probability",
            f"{normal_probability * 100:.2f}%"
        )

        st.progress(
            int(
                normal_probability * 100
            )
        )


    with probability_col2:

        st.metric(
            "🔴 Pneumonia Probability",
            f"{pneumonia_probability * 100:.2f}%"
        )

        st.progress(
            int(
                pneumonia_probability * 100
            )
        )


    # ========================================================
    # PDF REPORT FUNCTION
    # ========================================================

    def generate_pdf():

        buffer = BytesIO()

        pdf = canvas.Canvas(
            buffer,
            pagesize=A4
        )

        width, height = A4


        # ----------------------------------------------------
        # TITLE
        # ----------------------------------------------------

        pdf.setFont(
            "Helvetica-Bold",
            20
        )

        pdf.drawString(
            50,
            height - 60,
            "AI Pneumonia Detection Report"
        )


        pdf.setFont(
            "Helvetica",
            11
        )

        pdf.drawString(
            50,
            height - 90,
            "AI-Assisted Chest X-ray Analysis"
        )


        # ----------------------------------------------------
        # DATE
        # ----------------------------------------------------

        current_date = datetime.now().strftime(
            "%d-%m-%Y %H:%M"
        )

        pdf.drawString(
            50,
            height - 120,
            f"Analysis Date: {current_date}"
        )


        # ----------------------------------------------------
        # ANALYSIS RESULT
        # ----------------------------------------------------

        pdf.setFont(
            "Helvetica-Bold",
            14
        )

        pdf.drawString(
            50,
            height - 170,
            "Analysis Result"
        )


        pdf.setFont(
            "Helvetica",
            12
        )

        pdf.drawString(
            50,
            height - 200,
            f"Prediction: {result}"
        )

        pdf.drawString(
            50,
            height - 225,
            f"Confidence: {confidence:.2f}%"
        )

        pdf.drawString(
            50,
            height - 250,
            f"AI Severity Estimation: {severity}"
        )


        # ----------------------------------------------------
        # PROBABILITIES
        # ----------------------------------------------------

        pdf.setFont(
            "Helvetica-Bold",
            14
        )

        pdf.drawString(
            50,
            height - 300,
            "Prediction Probabilities"
        )


        pdf.setFont(
            "Helvetica",
            12
        )

        pdf.drawString(
            50,
            height - 330,
            f"Normal Probability: "
            f"{normal_probability * 100:.2f}%"
        )

        pdf.drawString(
            50,
            height - 355,
            f"Pneumonia Probability: "
            f"{pneumonia_probability * 100:.2f}%"
        )


        # ----------------------------------------------------
        # AI ASSESSMENT
        # ----------------------------------------------------

        pdf.setFont(
            "Helvetica-Bold",
            14
        )

        pdf.drawString(
            50,
            height - 405,
            "AI Assessment"
        )


        pdf.setFont(
            "Helvetica",
            11
        )

        text = pdf.beginText(
            50,
            height - 435
        )

        text.setLeading(
            18
        )

        # Split description into lines

        words = severity_description.split()

        line = ""

        for word in words:

            if len(
                line + " " + word
            ) > 85:

                text.textLine(
                    line
                )

                line = word

            else:

                if line:

                    line += " " + word

                else:

                    line = word


        if line:

            text.textLine(
                line
            )


        pdf.drawText(
            text
        )


        # ----------------------------------------------------
        # DISCLAIMER
        # ----------------------------------------------------

        pdf.setFont(
            "Helvetica-Bold",
            12
        )

        pdf.drawString(
            50,
            height - 510,
            "Important Disclaimer"
        )


        pdf.setFont(
            "Helvetica",
            10
        )


        disclaimer = (
            "This report is generated by an artificial intelligence "
            "model for educational and research purposes. "
            "It should not be considered a medical diagnosis. "
            "A qualified healthcare professional should review "
            "the X-ray and make the final clinical decision."
        )


        text = pdf.beginText(
            50,
            height - 535
        )

        text.setLeading(
            15
        )


        words = disclaimer.split()

        line = ""


        for word in words:

            if len(
                line + " " + word
            ) > 90:

                text.textLine(
                    line
                )

                line = word

            else:

                if line:

                    line += " " + word

                else:

                    line = word


        if line:

            text.textLine(
                line
            )


        pdf.drawText(
            text
        )


        # ----------------------------------------------------
        # SAVE PDF
        # ----------------------------------------------------

        pdf.save()

        buffer.seek(
            0
        )

        return buffer


    # ========================================================
    # DOWNLOAD PDF REPORT
    # ========================================================

    st.markdown("---")

    st.subheader(
        "📄 Generate Report"
    )


    pdf_file = generate_pdf()


    st.download_button(
        label="⬇️ Download PDF Report",
        data=pdf_file,
        file_name="pneumonia_ai_report.pdf",
        mime="application/pdf"
    )


# ============================================================
# FOOTER / DISCLAIMER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div class="disclaimer">
    ⚠️ <b>Medical Disclaimer:</b>
    This AI system is developed for educational and research purposes.
    The prediction and severity estimation should not be used as a
    substitute for professional medical advice or diagnosis.
    </div>
    """,
    unsafe_allow_html=True
)