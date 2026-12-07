"""Regenerate every table and figure in reports/ for the mid-term report.

    make report
    python scripts/make_report_figures.py --config configs/report.yaml

Aggregates of finished runs only (metrics, comparison tables, the runs' own figures); see
lungrisk.report. Research prototype, not for clinical use.
"""

from lungrisk.report import main

if __name__ == "__main__":
    main()
