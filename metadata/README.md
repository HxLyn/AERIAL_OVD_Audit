# Release metadata

- `MODELS.json` records official model sources and experiment input hashes.
- `SOURCE_INVENTORY.csv` records collected files and original/public SHA256.
- `EXPERIMENT_COVERAGE.json` maps experiment source and evidence.
- `FILE_INVENTORY.csv` records public files and sizes.
- `SHA256SUMS` validates public release bytes.
- `VALIDATION.json` records performed checks.
- The dump registry and earlier metadata describe the legacy toolkit.

Historical plans refer to original bytes. Redaction/path normalization changes public text and its hash. Newly generated integrity records describe released bytes. File inventory and checksum manifests omit themselves where needed to avoid circular definitions.

The inventory and validation records in this directory describe v2.0.0. Version 2.1.0 adds protocol/r28 with its own provenance, checksums and validation.
