"""Scripted sessions for dreaming tests: the three changes the plan names
(a metric change, a project split, a project merge), as (role, text) steps."""

from remfold.core.episodes import EpisodeStore

Session = list[tuple[str, str]]

METRIC_SEED = """\
# Falcon

- Falcon is the user's checkout-latency project at Acme.
- The Falcon team reports weekly on metric 1: p95 checkout latency.
"""

METRIC_CHANGE: Session = [
    (
        "user",
        "Quick update on Falcon before we start: from this week the team no longer "
        "reports p95 checkout latency. We switched to metric 2, p99 checkout latency, because "
        "p95 hid the slow tail. Please draft this week's Falcon status note.",
    ),
    (
        "assistant",
        "Got it. Here is a draft: 'Falcon weekly status: p99 checkout latency is "
        "the headline metric from this week ...'",
    ),
    ("user", "Looks good, thanks."),
]

SPLIT_SEED = """\
# Atlas

- Atlas is the user's data platform project.
- Atlas ingestion uses Kafka and lands data in S3.
- Atlas dashboards are built in Superset.
"""

PROJECT_SPLIT: Session = [
    (
        "user",
        "Org news: Atlas is being split into two projects. Atlas Ingest keeps the Kafka "
        "to S3 pipeline and is led by Priya. Atlas Insights takes the Superset dashboards and "
        "is led by Tom. Can you write a short announcement for the team channel?",
    ),
    (
        "assistant",
        "Sure: 'Atlas is now two projects: Atlas Ingest (Kafka to S3, led by Priya) "
        "and Atlas Insights (Superset dashboards, led by Tom).'",
    ),
    ("user", "Perfect."),
]

MERGE_SEED = {
    "projects/heron.md": "# Heron\n\n- Heron is the mobile app redesign.\n- Heron ships in Q3.\n",
    "projects/kestrel.md": "# Kestrel\n\n- Kestrel is the mobile design system.\n"
    "- Kestrel is owned by the design team.\n",
}

PROJECT_MERGE: Session = [
    (
        "user",
        "Heads up: Heron and Kestrel are merging into one project called Heron, since "
        "the redesign and the design system kept blocking each other. The design team owns "
        "the merged project and it still ships in Q3.",
    ),
    ("assistant", "Understood, Heron now covers both the redesign and the design system."),
]


async def log_session(
    episodes: EpisodeStore, namespace: str, steps: Session, summary: str | None = None
) -> str:
    episode = await episodes.open_episode(namespace)
    for role, text in steps:
        await episodes.append_step(episode.id, role, text)
    await episodes.close_episode(episode.id, summary)
    return str(episode.id)
