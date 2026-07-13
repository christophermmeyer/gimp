"""Image resizing tool backed by GIMP's Script-Fu ``gimp-image-scale``."""

from __future__ import annotations

from typing import Any

from ..gimp_runner import GimpRunner
from .base import Tool, ToolResult


def _scheme_string(value: str) -> str:
    """Quote a Python string for safe embedding in a Script-Fu snippet."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


class ResizeTool(Tool):
    """Resize (scale) an image.

    The tool supports three mutually-useful ways of specifying the target
    size, resolved in this priority order inside GIMP:

    1. ``percentage`` -> scale both dimensions by that percent.
    2. ``width`` and ``height`` -> scale to that box (optionally preserving
       the aspect ratio, fitting inside the box).
    3. a single ``width`` or ``height`` -> the other dimension is derived from
       the original aspect ratio.
    """

    name = "resize_image"
    description = (
        "Resize or scale an image to new pixel dimensions. Use this whenever "
        "the user wants to make an image larger or smaller, fit it to a "
        "specific width/height, or scale it by a percentage. Provide either a "
        "percentage, both width and height, or a single dimension (the other "
        "is computed from the aspect ratio)."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "width": {
                "type": "integer",
                "minimum": 1,
                "description": "Target width in pixels.",
            },
            "height": {
                "type": "integer",
                "minimum": 1,
                "description": "Target height in pixels.",
            },
            "percentage": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "Scale factor as a percentage of the original size "
                    "(e.g. 50 halves the image, 200 doubles it)."
                ),
            },
            "keep_aspect_ratio": {
                "type": "boolean",
                "default": True,
                "description": (
                    "When both width and height are given, preserve the aspect "
                    "ratio by fitting the image inside the width x height box."
                ),
            },
        },
        "additionalProperties": False,
    }

    def build_script(
        self,
        input_path: str,
        output_path: str,
        params: dict[str, Any],
    ) -> str:
        """Build the Script-Fu snippet for the requested resize."""
        width = params.get("width")
        height = params.get("height")
        percentage = params.get("percentage")
        keep_aspect = params.get("keep_aspect_ratio", True)

        if width is None and height is None and percentage is None:
            raise ValueError(
                "resize_image requires at least one of: width, height, percentage."
            )

        tw = int(width) if width is not None else -1
        th = int(height) if height is not None else -1
        pct = float(percentage) if percentage is not None else -1.0
        keep = "TRUE" if keep_aspect else "FALSE"

        in_str = _scheme_string(input_path)
        out_str = _scheme_string(output_path)

        # The size resolution is done inside Script-Fu so that dimensions
        # derived from the aspect ratio are based on the true original size.
        return f"""
(let* ((image (car (gimp-file-load RUN-NONINTERACTIVE {in_str} {in_str})))
       (ow (car (gimp-image-width image)))
       (oh (car (gimp-image-height image)))
       (tw {tw})
       (th {th})
       (pct {pct})
       (keep {keep})
       (nw ow)
       (nh oh))
  (cond
    ((> pct 0)
     (set! nw (round (* ow (/ pct 100.0))))
     (set! nh (round (* oh (/ pct 100.0)))))
    ((and (> tw 0) (> th 0))
     (if (= keep TRUE)
         (let* ((sx (/ tw ow)) (sy (/ th oh)) (s (min sx sy)))
           (set! nw (round (* ow s)))
           (set! nh (round (* oh s))))
         (begin (set! nw tw) (set! nh th))))
    ((> tw 0)
     (set! nw tw)
     (set! nh (round (* oh (/ tw ow)))))
    ((> th 0)
     (set! nh th)
     (set! nw (round (* ow (/ th oh))))))
  (set! nw (inexact->exact (round nw)))
  (set! nh (inexact->exact (round nh)))
  (if (< nw 1) (set! nw 1))
  (if (< nh 1) (set! nh 1))
  (gimp-image-scale image nw nh)
  (gimp-image-flatten image)
  (gimp-file-save RUN-NONINTERACTIVE image
                  (car (gimp-image-get-active-drawable image))
                  {out_str} {out_str})
  (gimp-image-delete image))
""".strip()

    def run(
        self,
        input_path: str,
        output_path: str,
        params: dict[str, Any],
        runner: GimpRunner,
    ) -> ToolResult:
        script = self.build_script(input_path, output_path, params)
        runner.run_script_fu(script)

        requested = {
            key: params[key]
            for key in ("width", "height", "percentage", "keep_aspect_ratio")
            if key in params
        }
        return ToolResult(
            output_path=output_path,
            message=(
                f"Resized image saved to {output_path} "
                f"(requested: {requested or 'defaults'})."
            ),
            metadata={"requested": requested},
        )
