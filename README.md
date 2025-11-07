# Striking Agent (Gemini + Pose)

An experimental two-stage **Muay Thai / striking analysis agent** built on:

- **Google Gemini** (via `langchain-google-genai`) for all classification & reasoning  
- **MediaPipe Pose + OpenCV** as a local “pose tool” to give the model extra motion context  
- **LangChain structured output** for clean JSON of segments and labels

The goal: given a short video clip of a strike (or small sequence), the agent:

1. **Segments** the video into coarse actions (`punch`, `kick`, `knee`, etc.).
2. **Refines** each segment into a fine-grained label (`lead jab`, `rear cross`, `rear low round kick`, …).
3. Uses a **pose-motion summary** to improve accuracy (no custom training; just a tool).

---

## Project Status

This is an early prototype that:

- ✅ Works end-to-end on local video files  
- ✅ Uses Gemini (no self-trained neural nets)  
- ✅ Incorporates pose estimation as a tool for additional signal  
- ⚠️ Still experimental: predictions can be wrong/inconsistent, especially on messy clips

---

## Project Structure

```text
strike_agent/
  README.md
  pyproject.toml or requirements.txt
  striking_agent/
    __init__.py
    config.py        # LLM model/temperature config
    models.py        # Pydantic schemas for coarse & fine segmentation
    prompts.py       # System prompts for Stage 1 & Stage 2
    chains.py        # LangChain + Gemini logic (video + pose → JSON)
    pose_tool.py     # MediaPipe Pose → compact pose-motion summary
    pipeline.py      # High-level “analyze_video” pipeline
    cli.py           # Command-line interface
