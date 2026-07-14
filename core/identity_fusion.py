from typing import Dict, Optional, Tuple

ChannelResult = Optional[Tuple[Optional[object], float, float]]

MIN_CHANNEL_CONFIDENCE = 0.2


def fuse(face: ChannelResult, gait: ChannelResult) -> Tuple[Optional[object], float, Dict[str, float]]:
    channels = {}
    if face is not None and face[2] >= MIN_CHANNEL_CONFIDENCE:
        channels['face'] = face
    if gait is not None and gait[2] >= MIN_CHANNEL_CONFIDENCE:
        channels['gait'] = gait

    if not channels:
        return None, 0.0, {'face': 0.0, 'gait': 0.0}

    total_confidence = sum(result[2] for result in channels.values())
    weights = {name: result[2] / total_confidence for name, result in channels.items()}

    winner_name = max(weights, key=weights.get)
    subject = channels[winner_name][0]

    contribution = {'face': 0.0, 'gait': 0.0}
    score_id = 0.0
    if subject is not None:
        for name, (person, score, _confidence) in channels.items():
            if person == subject:
                contribution[name] = round(weights[name], 4)
                score_id += weights[name] * score
        score_id = round(score_id, 4)

    return subject, score_id, contribution
