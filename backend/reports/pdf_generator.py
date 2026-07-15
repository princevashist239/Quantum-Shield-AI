from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image
)

from reportlab.lib.styles import getSampleStyleSheet
from datetime import datetime


def generate_pdf(
    pdf_path,
    image_path,
    heatmap_path,
    prediction,
    score
):

    doc = SimpleDocTemplate(pdf_path)

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "Quantum Shield AI Report",
            styles["Title"]
        )
    )

    content.append(
        Spacer(
            1,
            20
        )
    )

    content.append(
        Paragraph(
            f"Date: {datetime.now()}",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Prediction: {prediction}",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Confidence: {score}",
            styles["Normal"]
        )
    )

    content.append(
        Spacer(
            1,
            20
        )
    )

    content.append(
        Paragraph(
            "Original Image",
            styles["Heading2"]
        )
    )

    content.append(
        Image(
            image_path,
            width=250,
            height=250
        )
    )

    content.append(
        Spacer(
            1,
            20
        )
    )

    content.append(
        Paragraph(
            "Grad-CAM Heatmap",
            styles["Heading2"]
        )
    )

    content.append(
        Image(
            heatmap_path,
            width=250,
            height=250
        )
    )

    doc.build(content)


def generate_video_pdf(
    pdf_path,
    filename,
    prediction,
    confidence,
    frames_analyzed,
    raw_probability
):

    doc = SimpleDocTemplate(pdf_path)

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "Quantum Shield AI Report",
            styles["Title"]
        )
    )

    content.append(
        Spacer(
            1,
            20
        )
    )

    content.append(
        Paragraph(
            f"Date: {datetime.now()}",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Filename: {filename}",
            styles["Normal"]
        )
    )

    content.append(
        Spacer(
            1,
            20
        )
    )

    content.append(
        Paragraph(
            "Video Analysis Results",
            styles["Heading2"]
        )
    )

    content.append(
        Paragraph(
            f"Prediction: {prediction}",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Confidence: {confidence}%",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Frames Analyzed: {frames_analyzed}",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"Raw Probability: {raw_probability}",
            styles["Normal"]
        )
    )

    content.append(
        Spacer(
            1,
            20
        )
    )

    content.append(
        Paragraph(
            "Note: Video reports summarize frame-by-frame temporal analysis. "
            "No per-frame heatmap is included in this version of the report.",
            styles["Normal"]
        )
    )

    doc.build(content)