# Security Policy

## Prototype status

DeepDetect is a hackathon prototype. **Do not deploy to production without addressing the items below.**

## Reporting a vulnerability

Open an issue on GitHub with the label `security`. Please do not disclose exploits publicly until they have been fixed.

## Known security considerations

| Area | Status | Recommendation |
|------|--------|----------------|
| CORS | Open (`*`) | Restrict to your domain before production |
| Authentication | None | Add API key middleware (`X-API-Key` header) |
| File persistence | Files never stored | ✅ Safe |
| File size limit | 50 MB enforced | ✅ Safe |
| Input validation | MIME-type checking | Add magic-byte validation for richer spoofing protection |
| Dependencies | Pinned versions | Run `pip audit` regularly |
| Secrets | None hardcoded | Use environment variables for any future secrets |

## Environment variables

See `.env.example` for all configurable parameters. Never commit a `.env` file.

## Dependency updates

Run periodically:
```bash
pip install pip-audit
pip-audit -r backend/requirements.txt
```
