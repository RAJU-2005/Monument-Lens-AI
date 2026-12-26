# MonumentLens Speech Corpus (MSC-1.0)
## Multimodal Indian Heritage Tourism Speech Recognition Dataset

[![Dataset Version](https://img.shields.io/badge/Dataset-MSC--1.0-blue.svg)](https://github.com/monumentlens-ai)
[![Sample Rate](https://img.shields.io/badge/Sampling_Rate-16kHz_Mono_WAV-brightgreen.svg)](https://pytorch.org/audio)
[![Whisper Ready](https://img.shields.io/badge/Model-Whisper--Base_Compatible-orange.svg)](https://huggingface.co/openai/whisper-base)
[![Monuments](https://img.shields.io/badge/Heritage_Monuments-10_Sites-purple.svg)](https://whc.unesco.org/)

**MonumentLens Speech Corpus (MSC-1.0)** is an acoustic and natural language speech recognition benchmark explicitly developed for multimodal Indian heritage tourism intelligence. It pairs domain-specific architectural, historical, geographical, cultural, and contextual questions with high-fidelity speech recordings across 10 prominent Indian heritage monuments.

---

## 1. Monuments Covered (10 Classes)

| Monument ID | Monument Name | Location | Architectural Style |
|:---|:---|:---|:---|
| **MON001** | Charminar | Hyderabad, Telangana | Indo-Islamic architecture |
| **MON002** | Golden Temple (Harmandir Sahib) | Amritsar, Punjab | Sikh sacred architecture |
| **MON003** | Gol Gumbaz | Vijayapura, Karnataka | Deccan Indo-Islamic architecture |
| **MON004** | Hawa Mahal | Jaipur, Rajasthan | Rajput architecture with Mughal influences |
| **MON005** | India Gate | New Delhi | War memorial classical arch |
| **MON006** | Mysore Palace | Mysuru, Karnataka | Indo-Saracenic architecture |
| **MON007** | Qutub Minar | Delhi | Early Indo-Islamic architecture |
| **MON008** | Red Fort | Delhi | Mughal architecture |
| **MON009** | Stone Chariot at Vijaya Vittala Temple | Hampi, Karnataka | Vijayanagara / Dravidian temple architecture |
| **MON010** | Taj Mahal | Agra, Uttar Pradesh | Mughal marble architecture |

---

## 2. Dataset Structure and File Manifest

```
Dataset/Audio_Dataset/
├── questions.csv                 # 500 tourist questions across 10 monuments with split & metadata
├── questions.json                # JSON format of full 500-question benchmark
├── transcripts.csv              # Audio ID to verbatim transcript mapping
├── audio_metadata.csv           # Complete unified metadata record for every audio sample
├── audio_split_manifest.csv     # Lightweight partition manifest for training pipelines
├── dataset_statistics.json      # Exhaustive dataset statistics and acoustic parameters
├── README.md                    # This dataset documentation file
├── raw_audio/                   # Original uncompressed synthesized recordings
│   └── synthetic_train/         # 350 clean synthetic training WAV files
├── preprocessed/                # Preprocessed clean audio (16 kHz mono, -1.0 dBFS, silence-trimmed)
│   └── clean/                   # 350 normalized training WAV files
├── augmented_train/             # 350 acoustically augmented training audio files
└── human_recordings/            # Target directory for human validation and test recordings
    ├── validation/              # Pending collection (Assigned: 80 questions)
    └── testing/                 # Pending collection (Assigned: 70 questions)
```

---

## 3. Metadata Schema (`audio_metadata.csv`)

Every audio recording is tracked with the following 17 canonical fields:

1. `audio_id`: Unique identifier for the audio recording (e.g., `AUD_SYN_0001`, `AUD_AUG_0001`).
2. `question_id`: Pointer to the question record in `questions.csv` (`Q_MSC_0001` - `Q_MSC_0500`).
3. `question_family_id`: Family cluster ID (`FAM_MON001_01` - `FAM_MON010_50`) preserving semantic variations.
4. `monument_id`: Associated monument class (`MON001` - `MON010`).
5. `question_category`: Domain taxonomy (Historical, Architectural, Geographical, Cultural, Construction, Material, Recommendation, Contextual).
6. `transcript`: Exact text of the question spoken in the recording.
7. `audio_path`: Relative file path from workspace root.
8. `speaker_id`: Speaker identifier (`SPK_SYNTH_01` - `SPK_SYNTH_06`, or human `SPK_HUM_XX`).
9. `source_type`: Acoustic source category (`synthetic`, `synthetic_augmented`, `human`).
10. `voice_id`: Neural voice model ID (e.g., `en-IN-PrabhatNeural`, `en-IN-NeerjaNeural`).
11. `language`: Spoken dialect locale (`en-IN` prioritized).
12. `duration_seconds`: Audio duration in seconds (computed at 16 kHz).
13. `sampling_rate`: Standardized sampling rate (`16000` Hz).
14. `split`: Dataset partition assignment (`train`, `val`, `test`).
15. `is_augmented`: Boolean flag indicating whether acoustic perturbation was applied.
16. `augmentation_type`: Augmentation family name (`none`, `background_crowd_noise`, `white_noise`, `wind_noise`, `speed_variation`, `pitch_shift`, `reverberation`, `random_gain`).
17. `parent_audio_id`: Source audio ID from which the sample originated.

---

## 4. Question Family Splitting Protocol

Question families are strictly partitioned prior to speech synthesis to eliminate semantic leakage:

- **Training Partition (70%, 350 questions)**:
  - Synthetic Clean Speech: 350 audio files.
  - Domain-Augmented Speech: 350 audio files.
  - Total Training Samples: 700 audio recordings (~0.82 hours).
- **Validation Partition (16%, 80 questions)**:
  - Reserved exclusively for genuine human speakers.
  - Status: *PENDING_COLLECTION* (interactive recording via Notebook `08A`).
- **Testing Partition (14%, 70 questions)**:
  - Reserved exclusively for genuine human speakers (disjoint from validation speakers).
  - Status: *PENDING_COLLECTION*.

---

## 5. Acoustic Augmentation Taxonomy (Training Split Only)

To prepare models for acoustic challenges encountered at outdoor monument sites, 7 domain-specific augmentations are implemented:
1. **Background Crowd Murmur**: Simulates tourist crowd noise around monuments.
2. **Wind Turbulence**: Low-frequency aerodynamic buffeting (< 250 Hz).
3. **White Noise**: Thermal microphone pre-amplifier noise.
4. **Speed Perturbation**: Temporal stretching at 0.9x and 1.1x without pitch alteration.
5. **Mild Pitch Shifting**: $\pm 1.5$ semitones simulating speaker vocal pitch variance.
6. **Reverberation (Impulse Response)**: Multi-tap decaying reflection simulating stone courtyard acoustics.
7. **Random Gain Perturbation**: Dynamic range variation between $-3\text{ dB}$ and $+3\text{ dB}$.

---

## 6. Hugging Face & Whisper Compatibility

The dataset is fully formatted for OpenAI Whisper fine-tuning (`whisper-base`):
- All audio is standardized at 16,000 Hz, mono channel, 16-bit PCM WAV.
- Compatible with Hugging Face `datasets` via `Audio(sampling_rate=16000)`.
- Ready for feature extraction with `WhisperProcessor.from_pretrained("openai/whisper-base")` into 80-channel log-Mel filter banks.
