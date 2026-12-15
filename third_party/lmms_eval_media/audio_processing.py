# Extracted without algorithm changes from LMMs-Eval; see UPSTREAM.md and LICENSE.
from typing import List
import numpy as np


def split_audio(audio_arrays: np.ndarray, chunk_lim: int) -> List:
    """
    Splits the audio into chunks of a given length.
    Args:
        audio_arrays: The audio array to split.
        chunk_lim: The length of each chunk.
    Returns:
        A list of audio chunks.
    """
    audio_splits = []
    # Split the loaded audio to 30s chunks and extend the messages content
    for i in range(
        0,
        len(audio_arrays),
        chunk_lim,
    ):
        audio_splits.append(audio_arrays[i : i + chunk_lim])
    return audio_splits
