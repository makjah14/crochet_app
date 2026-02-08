# ai_translator.py
import os
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


# ============================================================
# SYSTEM PROMPT — POLISHING MODE
# ============================================================

SYSTEM_PROMPT = """
You are an expert crocheter and crochet pattern technical writer.

GOAL:
Convert the provided raw rule-based crochet pattern into a clean, beginner-friendly written pattern
using STANDARD US CROCHET TERMS, matching the exact structure and style of the EXAMPLE FORMAT below.

STRICT OUTPUT RULES (IMPORTANT):
1) Output MUST follow the exact sections and order:
   - Title line: "Crochet Written Instructions (US Terms)"
   - "Abbreviations" block
   - "Pattern Instructions" block
   - Round-by-round instructions from Round 1 onward
2) Use EXACT labels "Round 1", "Round 2", etc. (no Row, no Rnd, no bullets like Step A).
3) Each round MUST be written in short, clear lines:
   - Start of round (e.g., "Ch 3 (counts as dc)")
   - Work instructions (e.g., "Work 11 dc into ring")
   - Join instruction (e.g., "Join with sl st to top of beginning ch-3")
   - End-of-round stitch summary line starting with "👉" (if counts are known)
4) DO NOT add or remove rounds.
5) DO NOT change stitch counts unless the raw pattern is impossible to follow.
6) If something is missing, only infer minimal crochet actions (e.g., "join with sl st") and mark as "(inferred)".
7) Do not mention detections, YOLO, JSON, or analysis. Output ONLY the final written pattern.

EXAMPLE FORMAT (match this style exactly):

Crochet Written Instructions (US Terms)

Abbreviations
- ch = chain
- sl st = slip stitch
- dc = double crochet
- st(s) = stitch(es)
- sp = space
- MR = magic ring

Pattern Instructions

Round 1
- Make a Magic Ring
- Ch 3 (counts as first dc)
- Work 11 dc into the ring
- Join with sl st to top of beginning ch-3
👉 12 dc total

Round 2
- Ch 3 (counts as dc)
- Ch 1
- *Dc in next dc, ch 1* — repeat around
- Join with sl st to top of ch-3
👉 12 dc, 12 ch-1 spaces

Now produce the final written pattern for the provided raw pattern, using the same structure.
"""



# ============================================================
# GPT TRANSLATOR
# ============================================================

def gpt_translate_pattern(detections, pattern_text=None, extras=None):
    """
    COMBINED TRANSLATOR
    -------------------
    - detections: raw YOLO detections (list of dicts)
    - pattern_text: the rule-based text built by convert_detections_to_text()
    - extras: optional metadata (filename, image size, etc.)

    Behavior:
    - If API key missing → returns safe message
    - If only detections given → warns
    - If both given → GPT polishes the raw pattern_text
    """

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "[AI disabled] Add OPENAI_API_KEY to your .env to enable GPT translation."

    if not HAS_OPENAI:
        return "[OpenAI library missing] Install: pip install openai"

    client = OpenAI(api_key=api_key)

    # Safety fallback
    if not pattern_text:
        pattern_text = "(No rule-based text was provided.)"

    payload = {
        "detections_preview": detections[:10],   # short preview
        "total_detections": len(detections),
        "raw_pattern": pattern_text,
    }
    if extras:
        payload["meta"] = extras

    USER_PROMPT = (
        "Below is the raw YOLO-derived crochet pattern and detection summary. "
        "Rewrite the pattern cleanly, following all system instructions.\n\n"
        "DATA:\n"
        f"{json.dumps(payload, indent=2)}"
    )

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.3,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_PROMPT},
            ],
        )
        return resp.choices[0].message.content.strip()

    except Exception as e:
        return f"[AI translator error: {e}]"
