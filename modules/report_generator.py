"""
report_generator.py - one-page-ish PDF scorecard (uses fpdf2 with the built-in Helvetica font).
"""

import os
from datetime import datetime


def _s(text) -> str:
    """Built-in PDF fonts only know Latin-1; replace anything else so it never crashes."""
    return str(text).replace("\u2019", "'").replace("\u2013", "-").replace("\u2014", "-").encode("latin-1", "replace").decode("latin-1")


def generate_pdf_report(candidate_name, nlp, audio, video, scores, output_path):
    try:
        from fpdf import FPDF
    except ImportError as e:  # pragma: no cover
        raise ImportError("fpdf2 is not installed. Run: pip install fpdf2") from e

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    width = pdf.w - pdf.l_margin - pdf.r_margin
    NEXT = {"new_x": "LMARGIN", "new_y": "NEXT"}

    def heading(text):
        pdf.ln(3)
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(31, 56, 100)
        pdf.cell(width, 8, _s(text), **NEXT)
        pdf.set_text_color(0, 0, 0)

    def row(key, value):
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(width * 0.5, 7, _s(key), border=1)
        pdf.cell(width * 0.5, 7, _s(value), border=1, **NEXT)

    def bar(label, value):
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(width * 0.30, 7, _s(label), **{"new_x": "RIGHT", "new_y": "TOP"})
        x, y = pdf.get_x(), pdf.get_y()
        pdf.set_fill_color(230, 232, 240)
        pdf.rect(x, y + 1.5, width * 0.50, 4, style="F")
        pdf.set_fill_color(99, 102, 241)
        pdf.rect(x, y + 1.5, width * 0.50 * max(0.0, min(float(value), 100.0)) / 100.0, 4, style="F")
        pdf.set_x(x + width * 0.50)
        pdf.cell(width * 0.20, 7, _s(f"{value}/100"), align="R", **NEXT)

    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(width, 12, _s("Interview Evaluation Report"), align="C", **NEXT)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(width, 7, _s(f"Candidate: {candidate_name}    |    Generated: {datetime.now().strftime('%d %b %Y, %H:%M')}"), align="C", **NEXT)

    heading("Scorecard")
    bar("Overall", scores.overall_score)
    bar("Communication", scores.communication_score)
    bar("Confidence", scores.confidence_score)
    bar("Content relevance", scores.content_score)

    heading("Language metrics")
    row("Total words", nlp.word_count)
    row("Unique words", nlp.unique_word_count)
    row("Vocabulary richness (unique/total)", nlp.vocabulary_richness)
    row("Speaking pace (words/min)", nlp.words_per_minute)
    row("Filler words", f"{nlp.filler_word_count} ({nlp.filler_ratio * 100:.1f}%)")
    row("Sentiment", f"{nlp.sentiment_label} ({nlp.sentiment_compound})")
    row("Job description match", f"{nlp.job_match_score}%" if nlp.job_match_score is not None else "N/A")

    heading("Voice and delivery")
    row("Duration (s)", audio.duration_seconds)
    row("Average pitch (Hz)", audio.pitch_mean_hz)
    row("Pitch variation (Hz)", audio.pitch_std_hz)
    row("Average volume (dB)", audio.volume_mean_db)
    row("Volume variation (dB)", audio.volume_std_db)
    row("Long pauses", f"{audio.pause_count} ({audio.total_pause_seconds}s in total)")
    row("Speaking ratio", f"{audio.speaking_ratio * 100:.1f}%")

    if video is not None and video.frames_sampled > 0:
        heading("Video presence")
        row("Frames sampled", video.frames_sampled)
        row("Face presence", f"{video.face_presence_ratio * 100:.1f}%")
        row("Average face size (share of frame)", video.avg_face_size_ratio)

    heading("Feedback")
    pdf.set_font("Helvetica", "", 10)
    for point in scores.feedback:
        pdf.multi_cell(width, 6, _s("- " + point), **NEXT)

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(110, 110, 110)
    pdf.multi_cell(width, 4, _s("These scores come from an automated, rule-based analysis and are a decision-support aid, "
                                "not a sole basis for hiring or evaluation decisions."), **NEXT)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    pdf.output(output_path)
    return output_path
