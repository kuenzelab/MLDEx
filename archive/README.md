# archive/

Superseded code, kept because deleting it would destroy the record. **Not maintained, not in
any default path, and not needed to reproduce any result.**

| | |
|---|---|
| `analysis_stage1/` | the numbered stage pipeline (`00_` … `44_`) of the four-landscape stage of this project, with its own Makefile. Superseded by `tools/`. |
| `legacy_scripts/` | one-off analyses from the same period |
| `one_off/` | superseded utilities — notably `clean_and_header.py`, replaced by `tools/stamp_headers.py` |

`analysis_stage1/` expects to run from `src/mldex/analysis/`, where it used to live. That
directory no longer exists: `style.py`, the only part of it still in use, is now
`tools/figures/style.py`. Some of these scripts also write into a manuscript tree that is not part of this
repository and will fail until one is present. That is why they are archived rather than
wired into a target.

MLDEx is one project. The stage this code belongs to is an **earlier stage of the same
study**, not separate prior work, and is not cited as such anywhere.
