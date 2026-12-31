# Subtitle Search (Semantix)

Semantix is a Streamlit video-intelligence prototype. It uses subtitle transcripts to identify scenes, organize a video library, search scenes by meaning, and explore ad-match and monetization planning. It does not encode or edit video.

## What it does

- Ingest a YouTube video by URL/ID (fetch a public transcript when available, or upload `.srt`/`.vtt`) or upload a subtitle file with an optional video file.
- Split and analyze transcript cues into scenes using configurable minimum/maximum scene lengths and sensitivity; derive narrative, sentiment, brand-safety, and topic signals using local text-analysis code.
- Browse scene timelines and search across indexed scenes using hybrid lexical/semantic retrieval; compare similar scenes.
- Explore ad suitability and placement suggestions, manage a sample/custom ad inventory, and generate planning/report views.
- Optionally generate video metadata with Groq; if AI services are unavailable, the app falls back to heuristic metadata.

## Requirements

- Python 3.10 or 3.11 is recommended. Install packages from `requirements.txt`; semantic search uses Sentence Transformers/PyTorch and may download model weights at first use.
- YouTube transcript retrieval depends on the video having an accessible transcript. A YouTube Data API key can optionally be entered in the app for YouTube metadata.
- `GROQ_API_KEY` is optional and can be supplied through Streamlit secrets to enable Groq metadata generation. Without a working AI provider, heuristic metadata is used. The code attempts an Anthropic fallback, but its request currently does not supply an Anthropic authentication key, so do not rely on that fallback.
- A browser-accessible video player is optional; video uploads are kept in app session memory and can be large.

## Run locally

```bash
git clone https://github.com/sudeepdbg/Subtitle-search.git
cd Subtitle-search
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run App.py
```

Open the local URL printed by Streamlit (normally <http://localhost:8501>). To enable Groq metadata generation, create `.streamlit/secrets.toml` with:

```toml
GROQ_API_KEY = "your-key"
```

Keep the key out of version control. Configure the optional YouTube Data API key in the app sidebar; transcript fetching does not require that key but may fail for restricted or transcript-free videos.

## Architecture and state

`App.py` provides the Streamlit interface and coordinates the components under `core/`: subtitle parsing (`subtitle_parser.py`), scene segmentation and analysis (`scene_detector.py`), video/transcript metadata (`video_processor.py`), hybrid search and embeddings (`search_engine.py`, `embeddings.py`), and ad matching/planning (`ad_engine.py`).

The current library, indexes, uploaded video bytes, and generated metadata are stored in Streamlit session state. They are not persisted across sessions or process restarts. There is no separate database or server-side video storage in this repository.

## Tests

No automated test suite or test configuration is included.

## Limitations

Scene boundaries and content labels are heuristic analyses of subtitles, not frame-by-frame video understanding. No transcript means the text-based scene and search features cannot analyze the video. Ad suitability, placement, CPM, and monetization scores are prototype estimates, not guarantees of performance or revenue. YouTube transcript/API access may be limited by availability, permissions, network access, and provider policies.
