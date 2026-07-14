from django.utils import timezone

DECISION_GRANTED = 'допуск'
DECISION_DENIED = 'отказ'


def build_decision(subject, score_id: float, channel_contribution: dict,
                    state_category: str, components: dict) -> dict:
    if subject is None:
        decision = DECISION_DENIED
    elif not state_category:
        decision = DECISION_GRANTED
    else:
        decision = DECISION_GRANTED if state_category == 'норма' else DECISION_DENIED
    confidence_score = round(sum(channel_contribution.values()), 4)
    return {
        'subject_id': str(subject.subject_uid) if subject else None,
        'timestamp': timezone.now().strftime('%Y-%m-%dT%H:%M:%SZ'),
        'decision': decision,
        'score_id': round(score_id, 4),
        'confidence_score': confidence_score,
        'channel_contribution': channel_contribution,
        'state_category': state_category,
        'components': components,
    }


def from_log(log) -> dict:
    return {
        'subject_id': str(log.person.subject_uid) if log.person else None,
        'timestamp': log.timestamp.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'decision': log.decision or DECISION_DENIED,
        'score_id': round(log.score_id, 4),
        'confidence_score': round(sum(log.channel_contribution.values()), 4) if log.channel_contribution else 0.0,
        'channel_contribution': log.channel_contribution,
        'state_category': log.state_category,
        'components': log.pfs_components,
    }
