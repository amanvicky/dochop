# Contributing

Small, focused changes welcome.

- Run `python3 -m unittest discover -s tests` and `python3 bench.py` before opening a PR.
- Keep the CLI zero-dependency (standard library only) and the web app build-free.
- Ranking changes should come with a bench question that shows the difference, or a note on why the fixture can't show it.
- Plain commit messages, e.g. `fix: entity terms outrank rare junk in activation`.
