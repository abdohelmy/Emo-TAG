"""Default system and user prompts for M-TAG and GRPO target formats."""

import os

DEFAULT_PROMPTS = {
    "speech_emotion": (
        (
            "You are an affective audio expert. Follow the requested output format exactly "
            "and base the answer only on audible evidence."
        ),
        (
            "Analyze the input audio and output the speech followed by its emotion.\n\n"
            "Output exactly in this format:\n"
            "[speech] <speakerX>: \"transcript\", [emotion] emotion label.\n\n"
            "For multiple utterances, output one line per utterance in chronological order. "
            "Do not output timestamps or tone descriptions."
        ),
    ),
    "speech_timestamp_emotion": (
        (
            "You are an affective audio expert. Follow the requested output format exactly "
            "and base the answer only on audible evidence."
        ),
        (
            "Analyze the input audio and output timestamped speech followed by its emotion.\n\n"
            "Output exactly in this format:\n"
            "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
            "[emotion] emotion label.\n\n"
            "For multiple utterances, output one line per utterance in chronological order. "
            "Do not output tone descriptions."
        ),
    ),
    "speech_timestamp_sentiment_emotion": (
        (
            "You are an affective audio expert in emotion recognition.\n\n"
            "Guidelines:\n"
            "- Focus only on the audio.\n"
            "- Infer speech before sentiment and emotion.\n"
            "- Use timestamp tokens exactly as provided.\n"
            "- Follow the requested output format exactly."
        ),
        (
            "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
            "First determine the speaker's speech, then output the sentiment and final emotion label.\n\n"
            "Output exactly in this format:\n"
            "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
            "[sentiment] sentiment label, [emotion] emotion label.\n\n"
            "Requirements:\n"
            "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
            "- The sentiment label must describe the speaker's expressed polarity.\n"
            "- The emotion label must be the final affective interpretation of the audio.\n"
            "- For multiple utterances, output one line per utterance in chronological order.\n"
            "- Do not output tone descriptions."
        ),
    ),
    "speech_timestamp_tone_emotion": (
        (
            "You are an affective audio expert in emotion recognition.\n\n"
            "Guidelines:\n"
            "- Focus only on the audio.\n"
            "- Infer speech and tone before emotion.\n"
            "- Use timestamp tokens exactly as provided.\n"
            "- Follow the requested output format exactly."
        ),
        (
            "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
            "First determine the speaker's speech and tone, then output the final emotion label.\n\n"
            "Output exactly in this format:\n"
            "[speech] <speakerX>: \"transcript\" from <|0.00|>s to <|0.25|>s, "
            "[tone] tone description, [emotion] emotion label.\n\n"
            "Requirements:\n"
            "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
            "- The tone description must describe the speaker's audible vocal delivery.\n"
            "- The emotion label must be the final affective interpretation of the audio.\n"
            "- For multiple utterances, output one line per utterance in chronological order.\n"
            "- Do not output sentiment labels."
        ),
    ),
    "tone_timestamp_emotion": (
        (
            "You are an affective audio expert in emotion recognition.\n\n"
            "Guidelines:\n"
            "- Focus only on the audio.\n"
            "- Infer tone before emotion.\n"
            "- Use timestamp tokens exactly as provided.\n"
            "- Follow the requested output format exactly."
        ),
        (
            "Analyze the input audio and generate one structured annotation for emotion recognition.\n\n"
            "First determine the speaker's tone, then output the final emotion label.\n\n"
            "Output exactly in this format:\n"
            "[tone] <speakerX>: \"tone description\" from <|0.00|>s to <|0.25|>s,\n"
            "[emotion] emotion label.\n\n"
            "Requirements:\n"
            "- Use valid timestamp tokens such as <|0.00|>, <|0.25|>, <|0.50|>, and so on.\n"
            "- The emotion label must be the final affective interpretation of the audio."
        ),
    ),
    "timestamp_emotion": (
        (
            "You are an affective audio expert. Follow the requested output format exactly "
            "and base the answer only on audible evidence."
        ),
        (
            "Analyze the input audio and output the time span and emotion for each audible segment.\n\n"
            "Output exactly in this format:\n"
            "from <|0.00|>s to <|0.25|>s, [emotion] emotion label.\n\n"
            "For multiple segments, output one line per segment in chronological order. "
            "Do not output speech transcripts or tone descriptions."
        ),
    ),
}


def prompts_for_mode(target_mode):
    """Apply the launcher's prompt overrides for one target format."""
    system, user = DEFAULT_PROMPTS[target_mode]
    prefix = target_mode.upper()
    return (
        os.environ.get(f"{prefix}_SYSTEM_PROMPT", system),
        os.environ.get(f"{prefix}_USER_PROMPT", user),
    )
