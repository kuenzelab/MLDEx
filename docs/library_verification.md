# Library verification — `MLDEprism-16`

Checked against the **live ProteinGym reference catalogue**
(`OATML-Markslab/ProteinGym`, `reference_files/DMS_substitutions.csv`, 217 substitution
assays), retrieved 2026-08-10. Every accession below was matched programmatically, not
recalled. No cluster was used and no campaign was run.

**Headline: 6 of the 7 requested Tier-2 libraries and the highest-priority Tier-3 library are
not in ProteinGym 1.3.** Only GB1 clears. The set was rebuilt from libraries that do exist,
and every substitution is flagged below rather than made silently.

---

## 1. Requested → found

| # | requested | accession found | confirmed | note / fallback applied |
|---|---|---|---|---|
| 1 | GFP | `GFP_AEQVI_Sarkisyan_2016` | **Y** | local table present |
| 2 | YAP1 | `YAP1_HUMAN_Araya_2012` | **Y** | local table present |
| 3 | RASK | `RASK_HUMAN_Weng_2022_binding-DARPin_K55` | **Y** | local table present |
| 4 | PHOT | `PHOT_CHLRE_Chen_2023` | **Y** | local table present |
| 5 | GB1 *(stated 3-site)* | `SPG1_STRSG_Wu_2016` | **Y** | **is 4-site, not 3-site** — 76 singles = 4 × 19, and I measured 4 mutated positions directly |
| 6 | DHFR, 3-site | — | **N** | only `DYR_ECOLI_Nguyen_2023` / `DYR_ECOLI_Thompson_2019`, both **singles only** (multi = 0). Not a combinatorial library |
| 7 | T7-RNAP, 3-site | — | **N** | `VRPI_BPT7_Tsuboyama_2023_2WNM` is a T7 stability domain, singles only. The polymerase library is absent |
| 8 | TEV protease, 4-site | — | **N** | no TEV assay in the catalogue |
| 9 | TrpB1, 3-site | — | **N** | `TRPC_SACS2_Chan_2017` / `TRPC_THEMA_Chan_2017` are different proteins, 1,519 variants, singles only |
| 10 | TrpB3E, 3-site | — | **N** | as above |
| 11 | TrpB8, 4-site | — | **N** | as above |
| 12 | PhoQ *(stated Poelwijk)* | — | **N** | no PhoQ assay. **Attribution also wrong**: the 4-site PhoQ landscape is Podgornaia & Laub 2015, not Poelwijk |
| 13 | stability domain(s) | `UBE4B_HUMAN_Tsuboyama_2023_3L1X`, `HECD1_HUMAN_Tsuboyama_2023_3DKM` | **Y** | 64 Tsuboyama stability assays available; two selected, both majority multi-mutant |
| 14 | TEM-1 β-lactamase | `BLAT_ECOLX_Firnberg_2014` | **Y** | 4 BLAT assays available. Singles-only ⇒ `library_type: substitution` |
| 15 | 2nd combinatorial binding | `CAPSD_AAV2S_Sinai_2021` | **Y** | 42,328 variants, 99% multi-mutant |
| 16 | optional 2nd small scan | — | **dropped** | as instructed; the set reaches 16 without it |

## 2. Fallbacks — one chain terminated

The stated fallback for PhoQ was "second TrpB". **TrpB is also unavailable**, so that chain
has no terminus. Rather than leave slot 12 empty I used two libraries that serve its stated
purpose — an *independent* combinatorial epistasis source outside the Li corpus, small enough
to break the epistasis-versus-size collinearity:

- `F7YBW8_MESOW_Aakre_2015` — ParD/ParE toxin–antitoxin, 9,192 variants, **37 singles**
- `F7YBW8_MESOW_Ding_2023` — the same system, independently measured, 7,922 variants

**This is a substitution, and it is flagged, not silent.** Small-and-combinatorial is exactly
the cell the pilot needs: in the four-library corpus epistasis and library size are rank
correlated at +0.80 because every combinatorial library there is also large.

Other fallbacks were not needed — β-lactamase and the binding library both cleared.

## 3. What the catalogue does contain

Screening all 217 assays for majority-multi-mutant with ≥2,000 variants returns **34**,
spanning stability (16), organismal fitness (7), binding (5), activity (5) and expression (1).
A genuinely combinatorial 16-library set is assemblable from ProteinGym 1.3 — it is simply
not the Li et al. list. Notable finds not in the original request:

| accession | n | singles | note |
|---|---|---|---|
| `HIS7_YEAST_Pokusaeva_2019` | 496,137 | 168 | combinatorial **and** huge |
| `SPG1_STRSG_Olson_2014` | 536,962 | 1,045 | all pairs over 55 positions |
| `GRB2_HUMAN_Faure_2021` | 63,366 | 1,034 | SH3 doubles |
| `PABP_YEAST_Melamed_2013` | 37,708 | 1,187 | RRM doubles |
| `GCN4_YEAST_Staller_2018` | 2,638 | 33 | smallest combinatorial library |

## 4. Final set

16 entries in `config/libraries.yaml`: **11 combinatorial, 5 substitution**; binding 5,
fitness 7, activity 2, stability 2; 2,638 → 536,962 variants. All 16 accessions
programmatically confirmed present in the catalogue.

## 5. Consequences for the science

**Story A is unaffected.** H1 needs 16 libraries that differ; it does not need those
particular 16.

**The Li et al. reconciliation is lost as specified.** Six of the seven overlap libraries are
absent, so the expansion cannot be framed as a direct reconciliation with their corpus. Two
options, both open: ingest the missing landscapes from primary sources (each with its own
normalisation and wild-type convention to defend — and the published study's own third
conclusion is that preprocessing decisions can silently decide a benchmark), or state the
comparison as indirect. **This does not block launch.**

**The H3 pilot is better placed than before**, because ParD/ParE and GCN4 are small *and*
combinatorial, which is the cell that was missing. Whether that is enough to decorrelate
epistasis from size is measured, not assumed: `mldex.landscape.select_libraries` reports the
achieved worst-|ρ| once the archive is downloaded, and it goes into
`config/libraries.yaml` before launch.

## 6. Still needed

1. Download `DMS_ProteinGym_substitutions.zip` (release 1.3) → record retrieval date + MD5.
2. Run `landscape_covariates` over the 16, then `select_libraries`, and record the achieved
   worst-|ρ|.
3. Confirm the naming: **is `MLDEprism` a rename of the project, or the name of this library
   set?** Treated here as the set name; the project remains `MLDEx`. Not assumed either way.
4. Decide whether the six absent combinatorial landscapes are ingested from primary sources.
