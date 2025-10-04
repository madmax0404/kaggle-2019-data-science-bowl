from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .data import RawData


@dataclass(slots=True)
class FeatureBuilder:
    """Transform raw event logs into modeling features.

    The builder extracts interaction-level signals and rolls them up to
    assessment-level examples following the competition's evaluation protocol.
    """

    top_event_codes: int = 20
    top_titles: int = 10
    min_session_events: int = 1

    event_code_list_: List[int] = field(init=False, default_factory=list)
    title_list_: List[str] = field(init=False, default_factory=list)
    world_list_: List[str] = field(init=False, default_factory=list)
    win_code_: Dict[str, int] = field(init=False, default_factory=dict)

    def fit(self, raw: RawData) -> "FeatureBuilder":
        """Learn dataset-specific metadata from the combined train/test logs."""

        combined = (
            pd.concat([raw.train, raw.test], axis=0, ignore_index=True, sort=False)
            .dropna(subset=["installation_id"])
        )
        # ``event_code`` values are plentiful; focus on the most frequent ones.
        self.event_code_list_ = (
            combined["event_code"].value_counts().head(self.top_event_codes).index.astype(int).tolist()
        )
        self.title_list_ = (
            combined["title"].value_counts().head(self.top_titles).index.astype(str).tolist()
        )
        self.world_list_ = combined["world"].dropna().astype(str).unique().tolist()
        self.win_code_ = self._derive_win_codes(combined)
        return self

    # ---------------------------------------------------------------------
    # Public API
    # ---------------------------------------------------------------------
    def build_training_set(self, raw: RawData) -> Tuple[pd.DataFrame, pd.Series]:
        """Return ``(features, target)`` aligned with ``train_labels``."""

        features: List[Dict[str, float]] = []
        targets: List[int] = []
        labels = raw.train_labels.set_index(["installation_id", "game_session"])

        for installation_id, user_log in raw.train.groupby("installation_id", sort=False):
            if user_log.empty:
                continue
            user_log = user_log.sort_values("timestamp")
            history = _UserHistory(builder=self, installation_id=installation_id)
            rows, y = history.build_rows(user_log, labels)
            features.extend(rows)
            targets.extend(y)

        X = pd.DataFrame(features).fillna(0.0)
        y = pd.Series(targets, name="accuracy_group")
        # Ensure stable column order for downstream usage
        ordered_cols = sorted(col for col in X.columns if col not in {"installation_id", "game_session"})
        X = X[["installation_id", "game_session", *ordered_cols]].reset_index(drop=True)
        return X, y

    def build_inference_set(self, raw: RawData) -> pd.DataFrame:
        """Return one feature row per test installation for inference."""

        rows: List[Dict[str, float]] = []
        for installation_id, user_log in raw.test.groupby("installation_id", sort=False):
            if user_log.empty:
                continue
            user_log = user_log.sort_values("timestamp")
            history = _UserHistory(builder=self, installation_id=installation_id)
            row = history.build_inference_row(user_log)
            if row:
                rows.append(row)
        if not rows:
            return pd.DataFrame(columns=["installation_id", "game_session"])
        X_test = pd.DataFrame(rows).fillna(0.0)
        ordered_cols = sorted(col for col in X_test.columns if col not in {"installation_id", "game_session"})
        return X_test[["installation_id", "game_session", *ordered_cols]].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _derive_win_codes(self, df: pd.DataFrame) -> Dict[str, int]:
        """Return the event-code threshold that signals a correct assessment."""

        win_code = (
            df.loc[df["type"] == "Assessment", ["title", "event_code"]]
            .drop_duplicates()
            .groupby("title")["event_code"]
            .agg(lambda codes: self._select_win_code(list(codes)))
            .to_dict()
        )
        # Guard the canonical Bird Measurer exception (4110 vs 4100)
        if "Bird Measurer (Assessment)" in df["title"].unique():
            win_code.setdefault("Bird Measurer (Assessment)", 4110)
        return {str(k): int(v) for k, v in win_code.items()}

    @staticmethod
    def _select_win_code(codes: Iterable[int]) -> int:
        codes = list(codes)
        if not codes:
            return 4100
        # Prefer the highest code observed which typically corresponds to success.
        return int(sorted(codes)[-1])


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------


def _safe_slug(text: str) -> str:
    return (
        text.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
        .replace("&", "and")
    )


class _UserHistory:
    """Maintain rolling aggregates for a single ``installation_id``."""

    def __init__(self, builder: FeatureBuilder, installation_id: str):
        self.builder = builder
        self.installation_id = installation_id
        self.event_code_counts: Counter[int] = Counter()
        self.title_counts: Counter[str] = Counter()
        self.world_counts: Counter[str] = Counter()
        self.type_counts: Counter[str] = Counter()
        self.past_assessment_scores: List[float] = []
        self.sessions_played = 0
        self.total_actions = 0
        self.total_duration = 0

    # ------------------------------------------------------------------
    def build_rows(
        self,
        user_log: pd.DataFrame,
        labels: pd.DataFrame,
    ) -> Tuple[List[Dict[str, float]], List[int]]:
        rows: List[Dict[str, float]] = []
        targets: List[int] = []

        for session_id, session_df in user_log.groupby("game_session", sort=False):
            if len(session_df) < self.builder.min_session_events:
                continue
            session_type = session_df["type"].iloc[0]
            session_title = str(session_df["title"].iloc[0])
            feature_row = self._base_snapshot(session_id, session_title)
            assessment_stats = None

            if session_type == "Assessment":
                assessment_stats = self._assessment_features(session_df, session_title)
                feature_row.update(assessment_stats)
                if (self.installation_id, session_id) in labels.index:
                    rows.append(feature_row)
                    targets.append(int(labels.loc[(self.installation_id, session_id)]["accuracy_group"]))

            # Update history using the current session so later rows see it.
            self._update_history(session_df, session_title, session_type, assessment_stats)

        return rows, targets

    def build_inference_row(self, user_log: pd.DataFrame) -> Dict[str, float] | None:
        # Only final assessment counts for prediction.
        last_assessment = None
        for session_id, session_df in user_log.groupby("game_session", sort=False):
            if len(session_df) < self.builder.min_session_events:
                continue
            title = str(session_df["title"].iloc[0])
            session_type = session_df["type"].iloc[0]
            snapshot = self._base_snapshot(session_id, title)
            assessment_stats = None
            if session_type == "Assessment":
                assessment_stats = self._assessment_features(session_df, title)
                snapshot.update(assessment_stats)
                last_assessment = snapshot
            self._update_history(session_df, title, session_type, assessment_stats)
        return last_assessment

    # ------------------------------------------------------------------
    def _base_snapshot(self, session_id: str, session_title: str) -> Dict[str, float]:
        snapshot: Dict[str, float] = {
            "installation_id": self.installation_id,
            "game_session": session_id,
            "sessions_played": float(self.sessions_played),
            "total_actions": float(self.total_actions),
            "total_duration": float(self.total_duration),
            "history_assessments": float(len(self.past_assessment_scores)),
            "history_accuracy_mean": float(np.mean(self.past_assessment_scores))
            if self.past_assessment_scores
            else 0.0,
            "history_accuracy_std": float(np.std(self.past_assessment_scores))
            if len(self.past_assessment_scores) > 1
            else 0.0,
        }

        # Add per-event-code counters
        for code in self.builder.event_code_list_:
            snapshot[f"event_code_{code}_count"] = float(self.event_code_counts.get(code, 0))

        for title in self.builder.title_list_:
            snapshot[f"title_{_safe_slug(title)}_count"] = float(self.title_counts.get(title, 0))

        for world in self.builder.world_list_:
            snapshot[f"world_{_safe_slug(world)}_count"] = float(self.world_counts.get(world, 0))

        for activity_type in ("Game", "Activity", "Assessment", "Clip"):
            snapshot[f"type_{activity_type.lower()}_count"] = float(self.type_counts.get(activity_type, 0))

        snapshot[f"current_title_{_safe_slug(session_title)}"] = 1.0
        return snapshot

    def _assessment_features(self, session_df: pd.DataFrame, title: str) -> Dict[str, float]:
        win_code = self.builder.win_code_.get(title, 4100)
        attempts_df = session_df.loc[session_df["event_code"] == win_code]
        attempts = attempts_df.shape[0]
        correct = 0
        incorrect = 0
        if not attempts_df.empty:
            parsed = attempts_df["event_data"].map(_safe_parse_event)
            correct = int(sum(event.get("correct", False) for event in parsed))
            incorrect = attempts - correct
        accuracy = correct / attempts if attempts else 0.0
        duration = float(session_df["game_time"].iloc[-1]) if not session_df.empty else 0.0

        return {
            "assessment_attempts": float(attempts),
            "assessment_correct": float(correct),
            "assessment_incorrect": float(incorrect),
            "assessment_accuracy": float(accuracy),
            "assessment_duration": duration,
        }

    def _update_history(
        self,
        session_df: pd.DataFrame,
        title: str,
        session_type: str,
        assessment_stats: Dict[str, float] | None,
    ) -> None:
        self.sessions_played += 1
        self.total_actions += float(session_df["event_count"].sum())
        self.total_duration += float(session_df["game_time"].iloc[-1]) if not session_df.empty else 0.0

        self.title_counts[title] += 1
        self.type_counts[session_type] += 1
        world = str(session_df["world"].iloc[0]) if "world" in session_df else "Unknown"
        self.world_counts[world] += 1

        for code, count in session_df["event_code"].value_counts().items():
            self.event_code_counts[int(code)] += int(count)

        if assessment_stats is not None and assessment_stats["assessment_attempts"] > 0:
            self.past_assessment_scores.append(assessment_stats["assessment_accuracy"])

    # ------------------------------------------------------------------


def _safe_parse_event(value: str) -> Dict:
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {}
