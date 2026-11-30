# Repository collaboration files

We use `ISSUE_TEMPLATE/bug_report.md` to request the smallest reproducible
example and relevant environment details. We use `pull_request_template.md` to
record the purpose, validation, and release checks for proposed changes.

`workflows/software-check.yml` builds and installs the Python wheel, runs unit
tests and executes our invented small paired-input example on Windows and Linux.
These checks cover software integration. They do not establish successful
reproduction of the manuscript, a GPU environment or the external motif tools.
