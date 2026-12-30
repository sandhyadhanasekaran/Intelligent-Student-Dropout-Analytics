"""
interview_tab.py - plugs the AI-Driven Interview Intelligence Platform into the main dashboard.

It uses the same pipeline as the standalone interview app:
    transcribe -> analyze_transcript -> analyze_audio -> analyze_video -> compute_scores -> PDF

The heavy dependencies (faster-whisper, librosa, OpenCV ...) are OPTIONAL. If the `modules/`
package of the interview platform is not present, or its libraries are not installed, this tab
shows a short setup guide and the rest of the dropout system keeps working.

Typical use inside a college: let students practise mock interviews (placement / skill readiness),
or let counsellors review a recorded counselling-style conversation for communication quality.
"""

import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


def _load_pipeline():
    """Import the interview modules lazily. Returns (dict_of_functions, error_message)."""
    try:
        from modules.transcription import transcribe
        from modules.nlp_analysis import analyze_transcript
        from modules.audio_analysis import analyze_audio
        from modules.video_analysis import analyze_video
        from modules.scoring import compute_scores
        from modules.report_generator import generate_pdf_report
    except Exception as e:  # ImportError, or a missing third-party library inside a module
        return None, f"{type(e).__name__}: {e}"
    return {
        "transcribe": transcribe, "analyze_transcript": analyze_transcript,
        "analyze_audio": analyze_audio, "analyze_video": analyze_video,
        "compute_scores": compute_scores, "generate_pdf_report": generate_pdf_report,
    }, ""


def _radar(scores):
    labels = ["Communication", "Confidence", "Content relevance"]
    vals = [scores.communication_score, scores.confidence_score, scores.content_score]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    vals_c, angles_c = vals + vals[:1], angles + angles[:1]
    fig = plt.figure(figsize=(3.8, 3.8))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles_c, vals_c, color="#6366f1", lw=2)
    ax.fill(angles_c, vals_c, color="#6366f1", alpha=0.25)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_title("Interview scorecard", fontsize=11, pad=14)
    return fig


def render_interview_tab():
    st.markdown('<div class="section-header">AI-Driven Interview Intelligence Platform</div>', unsafe_allow_html=True)
    st.caption("Upload a recorded interview (audio or video) to get a communication, confidence and "
               "content-relevance scorecard. Scores are a decision-support aid, not a sole basis for decisions.")

    fn, err = _load_pipeline()
    if fn is None:
        st.warning("The interview pipeline is not set up yet, so this tab is switched off. "
                   "The rest of the system is unaffected.")
        st.markdown(
            "**To enable it**\n"
            "1. Copy the interview platform's `modules/` folder (transcription, nlp_analysis, audio_analysis, "
            "video_analysis, scoring, report_generator) next to `app.py`.\n"
            "2. Install its libraries: `pip install -r requirements-interview.txt` "
            "(ffmpeg for video comes bundled with `imageio-ffmpeg`, nothing else to install).\n"
            "3. Restart the app."
        )
        with st.expander("Technical detail"):
            st.code(err or "unknown error")
        return

    left, right = st.columns([1, 2])
    with left:
        candidate = st.text_input("Candidate name", value="Candidate", key="iv_name")
        model_size = st.selectbox("Transcription model size", ["tiny", "base", "small"], index=1, key="iv_model",
                                  help="Smaller = faster but less accurate.")
        job_desc = st.text_area("Job description (optional)", height=140, key="iv_jd",
                                placeholder="Paste the job description to measure relevance...")
    with right:
        upload = st.file_uploader("Upload interview recording", key="iv_file",
                                  type=["wav", "mp3", "m4a", "mp4", "mov", "avi", "webm"])
        run = st.button("Run interview analysis", type="primary", disabled=upload is None, key="iv_run")

    if run and upload is not None:
        suffix = os.path.splitext(upload.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(upload.read())
            path = tmp.name
        try:
            with st.spinner("Transcribing audio..."):
                transcript = fn["transcribe"](path, model_size=model_size)
            if not transcript.full_text.strip():
                st.error("No speech could be detected. Please upload a clearer recording.")
                return
            with st.spinner("Analysing language, voice and video..."):
                nlp = fn["analyze_transcript"](transcript.full_text, transcript.duration_seconds, job_desc)
                audio = fn["analyze_audio"](path)
                video = fn["analyze_video"](path)
                scores = fn["compute_scores"](nlp, audio, video)
            pdf_path = os.path.join(tempfile.gettempdir(), f"{candidate.replace(' ', '_')}_interview_report.pdf")
            fn["generate_pdf_report"](candidate, nlp, audio, video, scores, pdf_path)
            with open(pdf_path, "rb") as f:
                pdf_bytes = f.read()
            st.session_state["iv_result"] = {
                "candidate": candidate, "nlp": nlp, "audio": audio, "video": video, "scores": scores,
                "transcript": transcript.full_text, "pdf": pdf_bytes,
                "pdf_name": os.path.basename(pdf_path),
            }
        except Exception as e:
            st.error(f"Analysis failed: {type(e).__name__}: {e}")
        finally:
            if os.path.exists(path):
                os.remove(path)

    res = st.session_state.get("iv_result")
    if not res:
        st.info("Upload a recording and press **Run interview analysis**.")
        return

    s, nlp, audio, video = res["scores"], res["nlp"], res["audio"], res["video"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Overall", f"{s.overall_score}/100")
    m2.metric("Communication", f"{s.communication_score}/100")
    m3.metric("Confidence", f"{s.confidence_score}/100")
    m4.metric("Content relevance", f"{s.content_score}/100")

    c1, c2 = st.columns([1, 2])
    with c1:
        fig = _radar(s)
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        t1, t2, t3, t4 = st.tabs(["Language", "Voice", "Video", "Feedback"])
        with t1:
            st.dataframe(pd.DataFrame({
                "Metric": ["Total words", "Unique words", "Vocabulary richness", "Speaking pace (WPM)",
                           "Filler words", "Filler ratio", "Sentiment", "Job match"],
                "Value": [nlp.word_count, nlp.unique_word_count, nlp.vocabulary_richness, nlp.words_per_minute,
                          nlp.filler_word_count, f"{nlp.filler_ratio * 100:.1f}%",
                          f"{nlp.sentiment_label} ({nlp.sentiment_compound})",
                          f"{nlp.job_match_score}%" if nlp.job_match_score else "N/A"],
            }), hide_index=True)
            if getattr(nlp, "matched_keywords", None) or getattr(nlp, "missing_keywords", None):
                st.write("**Matched keywords:** " + (", ".join(nlp.matched_keywords) or "none"))
                st.write("**Missing keywords:** " + (", ".join(nlp.missing_keywords) or "none"))
        with t2:
            st.dataframe(pd.DataFrame({
                "Metric": ["Duration (s)", "Average pitch (Hz)", "Pitch variation (Hz)", "Average volume (dB)",
                           "Volume std-dev (dB)", "Long pauses", "Total pause time (s)", "Speaking ratio"],
                "Value": [audio.duration_seconds, audio.pitch_mean_hz, audio.pitch_std_hz, audio.volume_mean_db,
                          audio.volume_std_db, audio.pause_count, audio.total_pause_seconds,
                          f"{audio.speaking_ratio * 100:.1f}%"],
            }), hide_index=True)
        with t3:
            if video.frames_sampled > 0:
                st.dataframe(pd.DataFrame({
                    "Metric": ["Frames sampled", "Frames with face", "Face presence", "Average face size"],
                    "Value": [video.frames_sampled, video.frames_with_face,
                              f"{video.face_presence_ratio * 100:.1f}%", video.avg_face_size_ratio],
                }), hide_index=True)
            else:
                st.info("No video track detected (audio-only upload), so video metrics were skipped.")
        with t4:
            for point in s.feedback:
                st.markdown(f"- {point}")
    with st.expander("Full transcript"):
        st.write(res["transcript"])
    st.download_button("Download full PDF report", data=res["pdf"], file_name=res["pdf_name"],
                       mime="application/pdf", key="iv_pdf")
