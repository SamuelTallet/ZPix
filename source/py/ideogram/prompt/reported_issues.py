"""Issues of an Ideogram 4.6 caption, reported to user."""

from collections.abc import Callable
from html import escape

import gradio as gr


class ReportedIssues:
    """Issues found in a caption, as translated messages."""

    def __init__(self, t: Callable[[str], str]):
        self.t = t
        self.messages: list[str] = []

    def add(self, path: str, message: str, **values: int) -> None:
        """Add an issue.

        Args:
            path: Where the issue is, e.g. `style_description.medium`.
            message: Untranslated message, possibly with `values` placeholders.
        """
        self.messages.append(f"{path}: {self.t(message).format(**values)}")

    def warn(self, messages: list[str]) -> None:
        """Warn user about issues until they close the warning, if any."""
        if not messages:
            return

        items = "".join(f"<li>{escape(message)}</li>" for message in messages)
        gr.Warning(
            f"<ul>{items}</ul>{self.t('Invalid parts were left out.')}",
            title=self.t("The prompt doesn't follow the schema"),
            duration=None,
        )
