# Image split manifests

The DIOR CSV files list image IDs, filenames and dimensions from the retained study inputs. official_train.txt, official_val.txt and official_test.txt preserve the benchmark IDs used in the audit. The project development split remains distinct from the official benchmark validation list. The DOTA membership file maps each tiled image to its parent and training/evaluation assignment, including legacy source membership.

These are image identities and group assignments. They contain no benchmark images and do not resolve unknown upstream training exposure. Reconstruct annotations using the official datasets and supplied conversion/split code.
