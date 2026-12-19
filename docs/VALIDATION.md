# Release validation

`metadata/VALIDATION.json` records the final checks.

The validation covers Python source parsing, unit tests, retained class-AP/decision/contrast replay, compressed-log integrity, file-size limits, local documentation links, model-weight/image exclusion and private-data scanning.

Original GPU training and inference were not rerun for packaging. Official-source checks are recorded where a page responded. Some official sites timed out. Model downloads are linked to author/project pages and were not downloaded again to validate binary equivalence.

The OTA file hash identifies the experiment copy. Its equivalence to the author-hosted weight remains unverified. Historical plan seals identify original execution bytes. The public source inventory and SHA256 manifest identify normalized release bytes.

One retained PNG is a generated margin-sensitivity plot. It is not a benchmark image.

The final local check passed 10 tests. Static checks parsed 995 Python files and checked 78 shell scripts. All 236 compressed logs passed decoding/integrity checks. The portable replay checked 20 candidate-pool/baseline conditions and 189 crossed summaries and contrasts.

Historical DIOR acquisition helpers were adapted to local official-source archives. Original size/hash validation remains. Other archive source is retained with its historical whitespace.
