import streamlit as st
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
from transformers import pipeline
import tempfile
import os

# -----------------------------------------------------------
# 1. Initialize Models
# -----------------------------------------------------------

@st.cache_resource
def load_models():
    """Load the Hugging Face models for transcription and diagnosis."""
    # Speech-to-text model
    transcriber = pipeline("automatic-speech-recognition", 
                          model="openai/whisper-base")
    
    # Medical text analysis model (you can use other medical models)
    # Using a general medical QA model
    medical_assistant = pipeline("text2text-generation", 
                                model="google/flan-t5-large")
    
    return transcriber, medical_assistant

# -----------------------------------------------------------
# 2. Audio Recording Functions
# -----------------------------------------------------------

def record_audio(duration=10, sample_rate=16000):
    """Record audio from microphone."""
    st.info(f"🎤 Recording for {duration} seconds... Speak now!")
    audio_data = sd.rec(int(duration * sample_rate), 
                       samplerate=sample_rate, 
                       channels=1, 
                       dtype=np.int16)
    sd.wait()
    st.success("✅ Recording completed!")
    return audio_data, sample_rate

def save_audio_temp(audio_data, sample_rate):
    """Save audio to temporary file."""
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.wav')
    wav.write(temp_file.name, sample_rate, audio_data)
    return temp_file.name

# -----------------------------------------------------------
# 3. Transcription Function
# -----------------------------------------------------------

def transcribe_audio(audio_file, transcriber):
    """Convert audio to text using Whisper."""
    result = transcriber(audio_file)
    return result['text']

# -----------------------------------------------------------
# 4. Medical Analysis Function
# -----------------------------------------------------------

def analyze_conversation(doctor_text, patient_text, medical_assistant):
    """Analyze the medical conversation and provide diagnosis/management."""
    
    # Combine the conversation
    conversation = f"""
Medical Conversation:

Doctor: {doctor_text}

Patient: {patient_text}

Based on this medical conversation, provide:
1. Possible diagnosis
2. Recommended tests or examinations
3. Treatment plan or management suggestions
"""
    
    # Generate medical analysis
    result = medical_assistant(conversation, 
                              max_length=500, 
                              do_sample=True,
                              temperature=0.7)
    
    return result[0]['generated_text']

# -----------------------------------------------------------
# 5. Streamlit App Interface
# -----------------------------------------------------------

st.set_page_config(
    page_title="Medical Voice Diagnosis App",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Medical Conversation Diagnosis System")
st.markdown("Record doctor and patient conversations for AI-assisted diagnosis")
st.markdown("---")

# Load models
with st.spinner("Loading AI models... This may take a minute..."):
    transcriber, medical_assistant = load_models()

# Create two columns for doctor and patient
col1, col2 = st.columns(2)

# Initialize session state
if 'doctor_transcript' not in st.session_state:
    st.session_state.doctor_transcript = ""
if 'patient_transcript' not in st.session_state:
    st.session_state.patient_transcript = ""

# -----------------------------------------------------------
# Doctor's Section
# -----------------------------------------------------------

with col1:
    st.header("👨‍⚕️ Doctor")
    
    doctor_duration = st.slider("Recording Duration (seconds) - Doctor", 
                               5, 30, 10, key="doc_duration")
    
    if st.button("🎤 Record Doctor", key="record_doctor"):
        # Record audio
        audio_data, sample_rate = record_audio(doctor_duration)
        
        # Save to temp file
        audio_file = save_audio_temp(audio_data, sample_rate)
        
        # Transcribe
        with st.spinner("Transcribing doctor's audio..."):
            st.session_state.doctor_transcript = transcribe_audio(audio_file, transcriber)
        
        # Clean up
        os.unlink(audio_file)
    
    # Display transcript
    st.subheader("Doctor's Transcript:")
    doctor_text = st.text_area("Edit if needed:", 
                               st.session_state.doctor_transcript, 
                               height=200,
                               key="doctor_text")

# -----------------------------------------------------------
# Patient's Section
# -----------------------------------------------------------

with col2:
    st.header("🤒 Patient")
    
    patient_duration = st.slider("Recording Duration (seconds) - Patient", 
                                5, 30, 10, key="pat_duration")
    
    if st.button("🎤 Record Patient", key="record_patient"):
        # Record audio
        audio_data, sample_rate = record_audio(patient_duration)
        
        # Save to temp file
        audio_file = save_audio_temp(audio_data, sample_rate)
        
        # Transcribe
        with st.spinner("Transcribing patient's audio..."):
            st.session_state.patient_transcript = transcribe_audio(audio_file, transcriber)
        
        # Clean up
        os.unlink(audio_file)
    
    # Display transcript
    st.subheader("Patient's Transcript:")
    patient_text = st.text_area("Edit if needed:", 
                                st.session_state.patient_transcript, 
                                height=200,
                                key="patient_text")

# -----------------------------------------------------------
# Analysis Section
# -----------------------------------------------------------

st.markdown("---")
st.header("🔍 AI-Assisted Diagnosis & Management")

if st.button("🧠 Generate Diagnosis & Management Plan", type="primary"):
    if doctor_text.strip() and patient_text.strip():
        with st.spinner("Analyzing medical conversation..."):
            diagnosis = analyze_conversation(doctor_text, patient_text, medical_assistant)
            
            st.success("Analysis Complete!")
            st.subheader("📋 Medical Assessment:")
            st.write(diagnosis)
            
            # Option to download
            st.download_button(
                label="📥 Download Report",
                data=f"Doctor: {doctor_text}\n\nPatient: {patient_text}\n\nAnalysis:\n{diagnosis}",
                file_name="medical_report.txt",
                mime="text/plain"
            )
    else:
        st.warning("⚠️ Please record both doctor and patient conversations first!")

# -----------------------------------------------------------
# Instructions
# -----------------------------------------------------------

with st.expander("ℹ️ How to Use"):
    st.markdown("""
    1. **Record Doctor**: Click the button and speak the doctor's questions/observations
    2. **Record Patient**: Click the button and speak the patient's symptoms/responses
    3. **Review Transcripts**: Edit any transcription errors in the text boxes
    4. **Generate Analysis**: Click to get AI-assisted diagnosis and management suggestions
    
    **Note**: This is an AI-assisted tool and should not replace professional medical judgment.
    Always consult with qualified healthcare professionals for actual diagnosis and treatment.
    """)

# Disclaimer
st.markdown("---")
st.caption("⚠️ **Medical Disclaimer**: This application uses AI for educational and assistance purposes only. It does not provide medical advice, diagnosis, or treatment. Always consult qualified healthcare professionals for medical decisions.")