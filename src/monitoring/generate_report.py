"""
Model monitoring module (Evidently).

Responsibility: Compare a reference dataset (training data) against a
current dataset (recent production data) and generate drift reports.

This module is a skeleton. It will be fully implemented in Chapter 11.
The structure is defined now to keep the package complete.
"""

import logging

logger = logging.getLogger("monitoring.report")


def generate_data_drift_report(
    reference_path: str,
    current_path: str,
    output_path: str,
) -> None:
    """
    Generate an Evidently data drift report.

    Args:
        reference_path: Path to the reference (training) dataset CSV.
        current_path:   Path to the current (production/recent) dataset CSV.
        output_path:    Path where the HTML report will be saved.

    Will be implemented in Chapter 11.
    """
    logger.info("Monitoring module — full implementation in Chapter 11.")
    logger.info(f"  Reference data : {reference_path}")
    logger.info(f"  Current data   : {current_path}")
    logger.info(f"  Report output  : {output_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    generate_data_drift_report(
        reference_path="data/processed/features.csv",
        current_path="data/processed/current.csv",
        output_path="reports/drift_report.html",
    )