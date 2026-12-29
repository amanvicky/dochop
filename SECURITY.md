# Security

DocHop runs locally. The web app keeps your corpus in your browser's
localStorage and makes no network calls with it; the CLI reads files you
point it at and optionally writes a SQLite index you name.

Treat exported evidence packs like the documents they quote: they contain
verbatim passages. Check before sharing a pack from a private corpus.

Report vulnerabilities privately through GitHub's private vulnerability
reporting on this repository. Please do not attach private documents to a
report; a minimal synthetic corpus that reproduces the issue is enough.
