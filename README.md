# MonumentLens AI 2.0

> **Every monument has a story.**  
> *See. Ask. Listen. Explore.*

**MonumentLens AI 2.0** is an end-to-end, voice-interactive **trimodal heritage intelligence system** combining **computer vision**, **speech recognition**, **contrastive multimodal alignment**, **GAN-based data augmentation**, and **evidence-grounded Retrieval-Augmented Generation (RAG)**.

Developed as a Multimodal Machine Learning (MML) project at **Vidyashilp University**, the system enables tourists and researchers to photograph Indian heritage monuments, ask spoken or written questions, and receive historically grounded answers with source citations, neural voice playback, and geodesic proximity recommendations.

---

## 🎯 Project Idea & Core Capabilities

Cultural heritage sites often lack accessible, interactive, and historically verified guidance—especially for visitors who prefer voice interaction or want to explore architectural, historical, and material details on the spot. MonumentLens AI 2.0 addresses this by unifying three modalities (**Vision + Text + Speech**) into a single low-latency pipeline designed to run locally on consumer GPU hardware (NVIDIA GeForce RTX 2050, 4.29 GB VRAM):

- **Visual Monument Recognition:** Identifies 10 iconic Indian heritage monuments from tourist photographs using frozen **CLIP ViT-B/32** (512-d) embeddings and a trained **3-layer Deep MLP** classifier, alongside a zero-shot CLIP baseline with decision-margin uncertainty rejection ($\Delta = 0.08$).
- **Generative Data Augmentation (AC-GAN):** Trains a class-conditional 2D Convolutional **AC-GAN ($64 \times 64$)** to synthesize 500 diverse monument images while auditing against training-set memorization ($\text{NN-SSIM} < 0.31$).
- **Voice Querying (Whisper LoRA):** Fine-tunes **OpenAI Whisper-base** using parameter-efficient **LoRA** ($r=16, \alpha=32$) on the custom **MonumentLens Speech Corpus (MSC-1.0)** tailored for Indian English (`en-IN`) heritage queries.
- **Trimodal Gated Decision Fusion:** Projects Whisper acoustic features and **Sentence-BERT** (384-d) text embeddings into a shared **256-d contrastive space** (InfoNCE), then dynamically weights visual ($\alpha$), textual ($\beta$), and acoustic ($\gamma$) signals to re-rank historical passages.
- **Evidence-Grounded RAG & Epistemic Abstention:** Generates concise answers via **FLAN-T5** strictly grounded in **47 curated ASI & UNESCO passage chunks**, abstaining when evidence confidence is insufficient to prevent hallucinations.
- **Spatial Guidance & Neural Voice Output:** Computes great-circle **Haversine** distances across all 10 landmarks for nearby recommendations and synthesizes spoken responses using **Microsoft Edge-TTS**.

---

## 🔄 Work Process (5-Phase ML Lifecycle)

The project was engineered systematically across **5 sequential phases** documented in **16 executable Jupyter notebooks** (`MonumentLens_AI_V2/notebooks/`):

| Phase | Focus | Notebooks | Key Deliverables |
| :--- | :--- | :---: | :--- |
| **Phase 1: Data Engineering** | Dataset audit, manifest deduplication, speech corpus creation & acoustic augmentation | `01`, `08`, `08A`, `09` | Leakage-free 1,070-image manifest (1,000 train, 40 val, 30 test); MSC-1.0 Speech Corpus (500 questions, 700 WAVs); Gradio human recording studio |
| **Phase 2: Representation Learning** | Generative augmentation, visual/textual feature extraction, classifier benchmarking, ASR fine-tuning & contrastive alignment | `02`, `03`, `04`, `05`, `06`, `07`, `10`, `11` | 64×64 AC-GAN & 500 synthetic images; CLIP ViT-B/32 & Sentence-BERT 384-d indices; Deep MLP (100% test acc); Whisper LoRA (22.52% WER); 256-d Audio-Text projection heads |
| **Phase 3: Multimodal Integration** | Trimodal fusion experiments & neural TTS benchmarking | `12`, `13` | Experiments A–E comparing unimodal, late, and gated trimodal fusion (100% Recall@1, MRR 1.0); Edge-TTS synthesis (RTF 0.17–0.38) |
| **Phase 4: Evaluation & Ablation** | Robustness testing, perturbation analysis, and latency profiling | `14` | 8 research experiments covering augmentation impact, visual perturbations, latency (340–588 ms), and memory footprint (1.4 GB peak VRAM) |
| **Phase 5: System Deployment** | Unified inference engine & full-stack web application | `15`, `16` | 17-step unified backend inference pipeline (`FastAPI` + `PyTorch`) and 12-route `React` + `TypeScript` web application |

---

## 📊 Dataset Overview

MonumentLens AI 2.0 integrates a custom-curated **trimodal dataset** (`Dataset/`) covering **10 Indian heritage monuments**:
> *Charminar, Golden Temple (Amritsar), Gol Gumbaz, Hawa Mahal, India Gate, Mysore Palace, Qutub Minar, Red Fort, Stone Chariot (Hampi), and Taj Mahal.*

### 1. Visual Dataset
- **Raw Images:** **250** curated photographs (**25 images per monument**).
- **Audited Split:** **1,000** leakage-free augmented training images (`augmented_train/`), **40** validation images, and **30** held-out test images.
- **Synthetic Augmentation:** **500** class-conditional $64 \times 64$ images generated by the trained AC-GAN, verified for non-memorization ($\text{NN-SSIM} < 0.31$).

### 2. Historical Text Corpus
- **Source Material:** Curated from the **Archaeological Survey of India (ASI)** and **UNESCO World Heritage Centre** (`Dataset/MonumentLens_Historical_Corpus_10_Monuments/`).
- **Indexing:** Segmented into **47 historical passage chunks** and encoded into a dense **384-d Sentence-BERT** vector index.

### 3. MonumentLens Speech Corpus (`MSC-1.0`)
- **Questions:** **500** tourist questions (**50 per monument**) spanning **8 semantic categories**:
  - *Architectural (70), Recommendation (70), Geographical (60), Historical (60), Cultural (60), Construction (60), Material (60), Contextual (60)*.
- **Splits:** 350 train / 80 validation / 70 test questions.
- **Audio Recordings:** **700** active WAV files (**16 kHz, mono, PCM 16-bit**, ~0.817 hours total, mean duration 4.20 s) comprising:
  - **350** clean synthetic Indian English (`en-IN`) recordings across 6 speaker profiles (`SPK_SYNTH_01`–`06`).
  - **350** acoustically augmented recordings across **7 augmentation families** (50 each: *background crowd noise, white noise, wind noise, speed variation, pitch shift, reverberation, random gain*).
- **Feature Extraction:** Pre-computed STFT, Mel-spectrogram (80 bins for Whisper), Log-Mel, and MFCC representations.

---

## 🏛️ System Architecture

### Multimodal Inference Pipeline

```mermaid
flowchart LR
    subgraph Inputs
        I[Tourist Photograph]
        A[Spoken Voice Query]
        T[Text / Historical Inquiry]
    end

    subgraph Encoders ["Feature Extraction & Fine-Tuned Backbones"]
        I --> CLIP["CLIP ViT-B/32 (512-d)"] --> MLP["3-Layer Deep MLP\n(100% Test Acc)"]
        A --> WHISPER["Whisper-base + LoRA\n(22.52% WER)"] --> PROJ_A["Contrastive Projection\n(256-d InfoNCE)"]
        T --> SBERT["Sentence-BERT (384-d)\n47 ASI/UNESCO Chunks"] --> PROJ_T["Contrastive Projection\n(256-d InfoNCE)"]
    end

    subgraph Fusion ["Trimodal Intelligence & Grounded Generation"]
        MLP --> GATE["Gated Decision Fusion\n(α·Visual + β·Text + γ·Audio)\nRecall@1: 100% | MRR: 1.0"]
        PROJ_A --> GATE
        PROJ_T --> GATE
        GATE --> RAG["Grounded FLAN-T5 RAG\n+ Epistemic Abstention"]
    end

    subgraph Outputs
        RAG --> TTS["Edge-TTS (en-IN)\nNeural Voice Playback"]
        RAG --> GEO["Haversine Geodesic\nNearby Recommendations"]
    end
```

### Full-Stack Application Architecture (`MonumentLens_AI_V2/`)
- **Backend (`backend/`):** Python 3.12, **FastAPI**, **Uvicorn**, **PyTorch 2.5.1 (CUDA 12.1)**, HuggingFace Transformers, Sentence-Transformers, PEFT, Librosa, SoundFile, and Edge-TTS. Serves the unified 17-step inference pipeline and analytics endpoints.
- **Frontend (`frontend/`):** **React 18**, **TypeScript**, **Vite**, **Tailwind CSS**, **Framer Motion**, **Lucide Icons**, and **Leaflet**. Organized into two dedicated workspaces across 12 routes:
  - **Tourist Workspace:** Overview (`/`), Heritage AI Assistant (`/assistant`), Explore Heritage & Leaflet Map (`/explore`), Voice Assistant (`/voice`), Journey History (`/history`).
  - **Research Workspace:** GAN Studio (`/gan`), Audio Intelligence Lab (`/audio`), Model Analytics (`/analytics`), Multimodal Fusion Lab (`/fusion`), Dataset Explorer (`/dataset`), System Architecture (`/architecture`), About & Research (`/about`).

---

## 📈 Audited Model Performance

| Component / Metric | Result | Notes |
| :--- | :--- | :--- |
| **Deep MLP Classifier** | **100.0% Test Accuracy** | Macro F1: `1.000` on held-out partition |
| **Zero-Shot CLIP Baseline** | **80.0% Top-1 Accuracy** | Uncertainty rejection margin $\Delta = 0.08$ |
| **Whisper-base LoRA ASR** | **22.52% WER** | $-3.84\%$ relative error reduction over baseline |
| **Trimodal Gated Retrieval** | **100.0% Recall@1** | MRR: `1.000` across 47 ASI/UNESCO chunks |
| **AC-GAN Non-Memorization** | **$\text{NN-SSIM} < 0.31$** | Intra-class SSIM $\approx 0.98$; no training-set overfitting |
| **End-to-End Inference** | **~340–588 ms** | Measured locally on RTX 2050 (1.4 GB peak VRAM) |

---

## 📁 Repository Structure

```text
MML/
├── Dataset/                         # Raw & augmented images, MSC-1.0 audio corpus, ASI/UNESCO text corpus
├── MonumentLens_AI_V2/              # Primary production system (v2.0)
│   ├── backend/                     # FastAPI server, services, schemas, and inference API
│   ├── frontend/                    # React 18 + TypeScript + Vite web application
│   ├── notebooks/                   # 16-notebook ML lifecycle (01 through 16 + 08A)
│   ├── scripts/                     # Training, GAN evaluation, open-set calibration & benchmarking scripts
│   ├── tests/                       # End-to-end backend & master scenario tests
│   ├── outputs/                     # Trained checkpoints, embeddings, figures, synthetic images & logs
│   ├── docs/                        # Design system & responsive UI screenshots
│   └── launch_app.bat               # One-click Windows launcher
├── MonumentLens_Report/             # Final project report PDFs & presentation decks
├── PROJECT_PROGRESS.md              # Master execution log across all 5 phases & 16 notebooks
└── README.md                        # Repository documentation
```

---

## 🚀 Quickstart & Local Deployment

### Prerequisites
- **Python 3.12** (with CUDA 12.1 PyTorch recommended, or CPU fallback)
- **Node.js 18+** (for frontend development/builds)

### Option 1: One-Click Launcher (Windows)
Run `MonumentLens_AI_V2/launch_app.bat` (or execute from PowerShell):
```powershell
cd MonumentLens_AI_V2
.\launch_app.bat
```
This validates the Python/Node environments, verifies model checkpoints, builds/serves the frontend, starts FastAPI on `http://127.0.0.1:8000`, and opens the app in your browser.

### Option 2: Manual Launch
```powershell
cd MonumentLens_AI_V2
pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Then open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

---

## 📄 Attribution & License

Developed for academic research and evaluation in **Multimodal Machine Learning (MML)** at **Vidyashilp University**.  
Historical corpus passages are sourced for fair academic use from the **Archaeological Survey of India (ASI)** and **UNESCO World Heritage Centre**.
