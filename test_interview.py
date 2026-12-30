"""
test_interview.py - quick sanity check of the interview pipeline WITHOUT a speech model or a real recording.

Run with:   python test_interview.py
It checks: NLP analysis -> scoring -> PDF report (audio numbers are mocked).
"""

from modules.nlp_analysis import analyze_transcript
from modules.audio_analysis import AudioReport
from modules.video_analysis import VideoReport
from modules.scoring import compute_scores
from modules.report_generator import generate_pdf_report

SAMPLE_TRANSCRIPT = """
So, um, my name is Priya and I, uh, I have three years of experience working
as a, you know, backend developer using Python and Django. I have basically
worked on, like, building REST APIs and I am, um, familiar with PostgreSQL
and Docker. I really enjoy solving, like, complex problems and I think I
would be a great fit for this role because I am passionate about clean code
and scalable systems.
"""
SAMPLE_JOB_DESCRIPTION = (
    "We are looking for a backend developer skilled in Python, Django, "
    "REST APIs, PostgreSQL, and Docker with strong communication skills."
)


def main():
    print("1. Running NLP analysis on the sample transcript...")
    nlp = analyze_transcript(SAMPLE_TRANSCRIPT, duration_seconds=45, job_description=SAMPLE_JOB_DESCRIPTION)
    print(f"   words={nlp.word_count}  fillers={nlp.filler_word_count}  job match={nlp.job_match_score}%")
    print(f"   matched={nlp.matched_keywords}  missing={nlp.missing_keywords}")
    assert nlp.word_count > 50 and nlp.filler_word_count >= 5 and "python" in nlp.matched_keywords

    print("\n2. Using mocked audio metrics...")
    audio = AudioReport(duration_seconds=45, pitch_mean_hz=180, pitch_std_hz=22, volume_mean_db=-18,
                        volume_std_db=5, pause_count=2, total_pause_seconds=3.2,
                        long_pauses=[(10, 11.5), (20, 21.7)], speaking_ratio=0.85)
    video = VideoReport()

    print("\n3. Computing scores...")
    scores = compute_scores(nlp, audio, video)
    print(f"   overall={scores.overall_score}  communication={scores.communication_score}  "
          f"confidence={scores.confidence_score}  content={scores.content_score}")
    assert 0 <= scores.overall_score <= 100

    print("\n4. Generating the PDF report...")
    path = generate_pdf_report("Priya Sharma", nlp, audio, video, scores, "reports/sample_test_report.pdf")
    print(f"   -> {path}")
    print("\nAll good! Next: streamlit run app.py, open the Interview Intelligence tab and upload a recording.")


if __name__ == "__main__":
    main()
