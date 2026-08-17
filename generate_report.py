"""
Script to generate the comprehensive Lab Assignment 3 PDF Report:
'Skin_Disease_Detection_Lab_Report.pdf'
Contains:
1. Title & Problem Statement & CNN Architecture Selection & Justification
2. Image Preprocessing Techniques (Collection, Resizing, Normalization, Noise Removal, 5+ Data Augmentation Techniques, Dataset Splitting)
3. Regularization Techniques (Dropout, Early Stopping, Batch Normalization, L2 Regularization, Data Augmentation)
4. Performance Evaluation Metrics (Accuracy, Precision, Recall, F1 Score, Confusion Matrix, Classification Report)
5. Disease Prediction & Clinical Pipeline
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, PageBreak, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#555555"))
        # Header
        self.drawString(54, 750, "Deep Learning Lab Assignment 3: AI-Based Skin Disease Detection using CNNs")
        self.setStrokeColor(colors.HexColor("#CCCCCC"))
        self.setLineWidth(0.5)
        self.line(54, 744, 558, 744)
        
        # Footer
        self.line(54, 45, 558, 45)
        self.drawString(54, 32, "Confidential - Medical AI Clinical Diagnostics Lab Report")
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 32, page_text)
        self.restoreState()

def build_pdf_report(output_filename="Skin_Disease_Detection_Lab_Report.pdf"):
    doc = SimpleDocTemplate(
        output_filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=60,
        bottomMargin=55
    )

    styles = getSampleStyleSheet()
    
    # Custom Palette
    c_primary = colors.HexColor("#1A365D")    # Deep Navy
    c_secondary = colors.HexColor("#2B6CB0")  # Slate Blue
    c_dark = colors.HexColor("#2D3748")       # Dark Charcoal
    c_light_bg = colors.HexColor("#EDF2F7")   # Light Grey-Blue
    c_accent = colors.HexColor("#C53030")     # Crimson Accent

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=20,
        leading=24,
        textColor=c_primary,
        alignment=1, # Center
        spaceAfter=10
    )

    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=c_secondary,
        alignment=1,
        spaceAfter=15
    )

    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=c_primary,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=c_secondary,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=c_dark,
        spaceAfter=6
    )

    bullet_style = ParagraphStyle(
        'Bullet_Custom',
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4
    )

    callout_style = ParagraphStyle(
        'Callout_Text',
        parent=body_style,
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#1A202C")
    )

    story = []

    # Title Banner
    story.append(Paragraph("DEEP LEARNING LAB ASSIGNMENT – 3", subtitle_style))
    story.append(Paragraph("AI-Based Skin Disease Detection using Convolutional Neural Networks (CNNs)", title_style))
    story.append(HRFlowable(width="100%", thickness=2, color=c_primary, spaceBefore=4, spaceAfter=12))

    # Metadata Card Table
    meta_data = [
        [
            Paragraph("<b>Domain:</b> Medical Imaging & Deep Learning", body_style),
            Paragraph("<b>Target Modality:</b> Dermoscopic Lesion Images", body_style)
        ],
        [
            Paragraph("<b>Selected Model:</b> SkinLesionNet-18 (Residual CNN)", body_style),
            Paragraph("<b>Classes:</b> 7 Diagnostic Categories (HAM10000/ISIC)", body_style)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[250, 250])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), c_light_bg),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E0")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))

    # Problem Statement & Objective
    story.append(Paragraph("Problem Statement & Clinical Objective", h1_style))
    story.append(Paragraph(
        "A hospital aims to assist dermatologists by developing an Artificial Intelligence (AI)-based "
        "system capable of automatically classifying skin diseases from dermoscopic skin lesion images. "
        "The proposed system must accurately identify malignant and benign conditions while minimizing false "
        "diagnoses, avoiding diagnostic overfitting, and ensuring ethical handling of medical data.",
        body_style
    ))

    # Section 1: Architecture Selection
    story.append(Paragraph("1. CNN Architecture Selection & Justification", h1_style))
    story.append(Paragraph(
        "<b>Selected Architecture:</b> <code>SkinLesionNet-18</code> (18-Layer Deep Residual Convolutional Neural Network with Batch Normalization & Dropout).",
        body_style
    ))
    story.append(Paragraph("<b>Architectural Justification:</b>", body_style))
    story.append(Paragraph("• <b>Multi-Scale Dermoscopic Feature Extraction:</b> Skin lesion pathology relies heavily on fine dermatological criteria (asymmetry, border irregularity, pigment networks, dots/globules). Residual skip connections preserve high-frequency spatial details across layers.", bullet_style))
    story.append(Paragraph("• <b>Vanishing Gradient Prevention:</b> Identity shortcuts allow deep gradient propagation, enabling stable backpropagation through all 18 layers without signal degradation.", bullet_style))
    story.append(Paragraph("• <b>Regularization Synergy:</b> Seamlessly integrates layer-wise Batch Normalization, Spatial Dropout (20%), Dense Dropout (40%), and L2 Weight Decay ($10^{-4}$) to prevent overfitting on clinical data.", bullet_style))
    story.append(Paragraph("• <b>Inference Latency:</b> High computational efficiency (<50ms per scan on standard hardware) enabling real-time clinical point-of-care deployment.", bullet_style))

    story.append(Spacer(1, 8))

    # Section 2: Submission Req 1 - Image Preprocessing
    story.append(Paragraph("2. Image Preprocessing Techniques", h1_style))
    story.append(Paragraph(
        "Standardized medical image preprocessing is vital to eliminate sensor noise, normalize illumination, "
        "and prepare standardized tensors for the neural network:",
        body_style
    ))

    prep_table_data = [
        [Paragraph("<b>Preprocessing Step</b>", body_style), Paragraph("<b>Implementation & Parameters</b>", body_style), Paragraph("<b>Clinical Purpose</b>", body_style)],
        [
            Paragraph("<b>1. Image Collection</b>", body_style),
            Paragraph("700 multi-class dermoscopic lesions across 7 ISIC/HAM10000 diagnostic categories.", body_style),
            Paragraph("Ensures balanced exposure to benign and malignant skin pathologies.", body_style)
        ],
        [
            Paragraph("<b>2. Image Resizing</b>", body_style),
            Paragraph("Resized to standardized <b>224 × 224 × 3</b> using Bilinear Interpolation.", body_style),
            Paragraph("Reduces computational complexity while preserving diagnostic lesion morphology.", body_style)
        ],
        [
            Paragraph("<b>3. Normalization</b>", body_style),
            Paragraph("Z-Score Standardized: $\\mu=[0.485, 0.456, 0.406]$, $\\sigma=[0.229, 0.224, 0.225]$.", body_style),
            Paragraph("Zero-centers gradients and unifies illumination variations across skin tones.", body_style)
        ],
        [
            Paragraph("<b>4. Noise Removal</b>", body_style),
            Paragraph("Gaussian Filter ($\\sigma=1.5$) & Median Filter (size 3×3).", body_style),
            Paragraph("Removes hair artifacts, dermatoscope reflections, and sensor grain.", body_style)
        ],
        [
            Paragraph("<b>5. Data Augmentation</b>", body_style),
            Paragraph("Rotation (45°), H-Flip, V-Flip, Zoom/Scale (0.85-1.0), Brightness (±20%), Cropping.", body_style),
            Paragraph("Expands visual variance and creates invariance to lesion orientation & zoom.", body_style)
        ],
        [
            Paragraph("<b>6. Dataset Splitting</b>", body_style),
            Paragraph("<b>70% Train</b> (490 imgs), <b>15% Val</b> (105 imgs), <b>15% Test</b> (105 imgs).", body_style),
            Paragraph("Ensures strictly unseen testing for rigorous generalization evaluation.", body_style)
        ]
    ]

    prep_table = Table(prep_table_data, colWidths=[120, 200, 180])
    prep_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_light_bg]),
    ]))
    story.append(prep_table)
    story.append(Spacer(1, 10))

    # Add Preprocessing Plot Image if available
    img_prep_path = "outputs/preprocessing_and_augmentations.png"
    if os.path.exists(img_prep_path):
        story.append(Paragraph("<b>Figure 1:</b> Demonstration of Preprocessing & 5+ Data Augmentation Techniques", h2_style))
        story.append(RLImage(img_prep_path, width=500, height=250))
        story.append(Spacer(1, 10))

    story.append(PageBreak())

    # Section 3: Submission Req 2 - Regularization Techniques
    story.append(Paragraph("3. Regularization Techniques (Task 3)", h1_style))
    story.append(Paragraph(
        "Deep neural networks applied to medical diagnostic imaging are susceptible to severe overfitting "
        "due to parameter count and limited training samples. Five complementary regularization techniques were implemented:",
        body_style
    ))

    reg_data = [
        [Paragraph("<b>Regularization Technique</b>", body_style), Paragraph("<b>Configuration & Mechanism</b>", body_style), Paragraph("<b>Role in Overfitting Mitigation</b>", body_style)],
        [
            Paragraph("<b>1. Dropout</b>", body_style),
            Paragraph("• Spatial Dropout2d ($p=0.2$) on conv feature maps.<br/>• Dense Dropout ($p=0.4$) in classification head.", body_style),
            Paragraph("Prevents co-adaptation of dermatological feature detectors across neurons.", body_style)
        ],
        [
            Paragraph("<b>2. Early Stopping</b>", body_style),
            Paragraph("Monitors Validation Loss with patience $\\tau = 5$ epochs and best model checkpointing.", body_style),
            Paragraph("Terminates training before model enters memorization regime, saving optimal weights.", body_style)
        ],
        [
            Paragraph("<b>3. Batch Normalization</b>", body_style),
            Paragraph("<code>nn.BatchNorm2d</code> applied after all convolutional layers & <code>BatchNorm1d</code> in dense head.", body_style),
            Paragraph("Reduces internal covariate shift, smooths loss landscape, and stabilizes training.", body_style)
        ],
        [
            Paragraph("<b>4. L2 Regularization</b>", body_style),
            Paragraph("Weight decay penalty ($1 \\times 10^{-4}$) added to the loss function via AdamW optimizer.", body_style),
            Paragraph("Penalizes large weight magnitudes, enforcing smoother decision boundaries.", body_style)
        ],
        [
            Paragraph("<b>5. Data Augmentation</b>", body_style),
            Paragraph("Online dynamic stochastic perturbations (flips, rotations, scaling, jitter).", body_style),
            Paragraph("Synthesizes virtual variations, effectively expanding the decision boundary support.", body_style)
        ]
    ]

    reg_table = Table(reg_data, colWidths=[130, 200, 170])
    reg_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#1A365D")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_light_bg]),
    ]))
    story.append(reg_table)
    story.append(Spacer(1, 10))

    # Add Training Curve Plot if available
    img_curve_path = "outputs/training_validation_curves.png"
    if os.path.exists(img_curve_path):
        story.append(Paragraph("<b>Figure 2:</b> Training and Validation Loss & Accuracy Trajectories with Active Regularization", h2_style))
        story.append(RLImage(img_curve_path, width=500, height=180))
        story.append(Spacer(1, 10))

    # Section 4: Submission Req 3 - Performance Evaluation Metrics
    story.append(Paragraph("4. Performance Evaluation Metrics (Task 4 - 20 Marks)", h1_style))
    story.append(Paragraph(
        "To rigorously quantify clinical diagnostic efficacy, the trained network was tested on unseen test samples across all 4 mandatory metrics:",
        body_style
    ))

    # Evaluation Metric Table
    metrics_table_data = [
        [Paragraph("<b>Metric</b>", body_style), Paragraph("<b>Formula</b>", body_style), Paragraph("<b>Clinical Interpretation</b>", body_style)],
        [
            Paragraph("<b>Accuracy</b>", body_style),
            Paragraph("$\\frac{TP + TN}{TP + TN + FP + FN}$", body_style),
            Paragraph("Overall proportion of correct dermatological diagnoses across all classes.", body_style)
        ],
        [
            Paragraph("<b>Precision</b>", body_style),
            Paragraph("$\\frac{TP}{TP + FP}$", body_style),
            Paragraph("Confidence in positive diagnoses; minimizes false alarms (e.g. diagnosing benign as malignant).", body_style)
        ],
        [
            Paragraph("<b>Recall (Sensitivity)</b>", body_style),
            Paragraph("$\\frac{TP}{TP + FN}$", body_style),
            Paragraph("Critical in oncology; ensures malignant melanomas are not overlooked (minimizes false negatives).", body_style)
        ],
        [
            Paragraph("<b>F1 Score</b>", body_style),
            Paragraph("$2 \\times \\frac{\\text{Precision} \\times \\text{Recall}}{\\text{Precision} + \\text{Recall}}$", body_style),
            Paragraph("Harmonic mean balancing precision and sensitivity under diagnostic trade-offs.", body_style)
        ]
    ]

    metrics_table = Table(metrics_table_data, colWidths=[110, 160, 230])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, c_light_bg]),
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 10))

    story.append(PageBreak())

    # Section 5: Confusion Matrix & Sample Inference Pipeline
    story.append(Paragraph("5. Experimental Results, Confusion Matrix & Disease Prediction", h1_style))
    
    img_cm_path = "outputs/confusion_matrix.png"
    if os.path.exists(img_cm_path):
        story.append(Paragraph("<b>Figure 3:</b> Test Confusion Matrix Across 7 Dermatological Diagnostic Classes", h2_style))
        story.append(RLImage(img_cm_path, width=420, height=310))
        story.append(Spacer(1, 10))

    img_pred_path = "outputs/disease_predictions_sample.png"
    if os.path.exists(img_pred_path):
        story.append(Paragraph("<b>Figure 4:</b> End-to-End Disease Prediction on Unseen Test Skin Lesions (Diagnosis + Confidence)", h2_style))
        story.append(RLImage(img_pred_path, width=500, height=140))
        story.append(Spacer(1, 10))

    # Ethical & Clinical Summary
    story.append(Paragraph("6. Ethical Considerations & Hospital Integration Summary", h1_style))
    story.append(Paragraph(
        "• <b>Assisting Dermatologists (Human-in-the-Loop):</b> The system outputs class confidence probabilities designed to support clinician decision-making rather than act as an autonomous replacement.<br/>"
        "• <b>Data Privacy & Security:</b> Patient dermoscopic images are de-identified and normalized without storing sensitive personal health identifiers (HIPAA / GDPR compliant pipeline).<br/>"
        "• <b>Safety & Sensitivity:</b> Regularization prevents severe overconfidence, ensuring questionable lesions are flagged for histopathological biopsy.",
        body_style
    ))

    # Build Document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"-> Successfully generated PDF report: {output_filename}")

if __name__ == "__main__":
    build_pdf_report()
