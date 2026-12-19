# Execution logs

`INDEX.csv` lists retained complete gzip-compressed log files. Selected logs retain all lines. The archive covers training, loading checks, inference, matching/scoring and controllers.

Failed or superseded executions are retained when they explain a correction. Identify final versions through the experiment map and completion records.

Private server addresses, usernames, machine-specific roots and download endpoint references were replaced with neutral placeholders. Log sequence and scientific output are retained. Public text bytes therefore differ from originals. Source/public hashes are recorded separately in `metadata/SOURCE_INVENTORY.csv`.

Read an indexed file with Python gzip or a local archive tool. GitHub's source archive includes the compressed logs.
