"""Transcript reduction service.

Runs a locally-installed, rule-based transcript reducer (the ``transcript_reducer``
package) over a recording's stored transcription to strip filler, fix common
misspellings, collapse verbose phrasing, and drop empty turns. The point is to shrink
the transcript at the source so every downstream consumer — the stored transcript, the
LLM summary, and anything the user copies out — spends fewer tokens.

Reduction runs *in place*: the reduced transcript replaces the stored one. For diarized
recordings (stored as a JSON list of ``{speaker, sentence, start_time, end_time}``
segments) it reduces each segment's ``sentence`` text and preserves the segment structure,
so click-to-seek, per-segment timestamps, and later speaker renaming keep working. For
non-diarized recordings (plain text) it runs the flat text pipeline.

Behavior is controlled by environment variables:
- ``TRANSCRIPT_REDUCER_ENABLED`` (default "true") — set to "false" to disable entirely.
- ``TRANSCRIPT_REDUCER_CONFIG`` — path to a YAML config deep-merged over the reducer's
  bundled defaults. Unset => bundled defaults.

The caller is responsible for committing the session. This function never raises for
recoverable problems; if the reducer is unavailable or errors, it logs and returns False
so the transcription pipeline continues with the original transcript untouched.
"""

import json
import os

from flask import current_app


def _enabled():
    return os.environ.get("TRANSCRIPT_REDUCER_ENABLED", "true").strip().lower() == "true"


def reduce_recording_transcription(recording):
    """Reduce ``recording.transcription`` in place. Returns True if it was modified.

    Does not commit — the caller commits. Returns False (leaving the transcript
    unchanged) when disabled, when there is nothing to reduce, or when the reducer is
    unavailable.
    """
    if not _enabled():
        return False

    raw = recording.transcription
    if not raw or not isinstance(raw, str):
        return False

    # Imported lazily so the app still boots if the reducer isn't installed on the path.
    from transcript_reducer import load_config, reduce, reduce_segments

    config = load_config(os.environ.get("TRANSCRIPT_REDUCER_CONFIG") or None)

    # Diarized transcripts are stored as a JSON list of segment dicts; reduce those at the
    # segment level to preserve structure. Anything else is treated as flat text.
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        data = None

    original_len = len(raw)
    if isinstance(data, list):
        reduced = json.dumps(reduce_segments(data, config))
    else:
        reduced = reduce(raw, config)

    if reduced == raw:
        return False

    recording.transcription = reduced
    current_app.logger.info(
        "Transcript reduction: recording %s chars %d->%d (%.1f%%)",
        getattr(recording, "id", "?"),
        original_len,
        len(reduced),
        (original_len - len(reduced)) / original_len * 100 if original_len else 0.0,
    )
    return True
