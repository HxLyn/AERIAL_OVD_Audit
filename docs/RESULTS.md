# Key results

| Item | Value |
|---|---:|
| Median equivalent object side at S=800, DIOR / DOTAv2 | 41.0 / 17.8 px |
| DIOR e P10/P25/P50/P75/P90 | 14.70 / 24.42 / 40.99 / 116.52 / 237.39 px |
| DOTAv2 e P10/P25/P50/P75/P90 | 6.20 / 9.38 / 17.82 / 30.31 / 50.00 px |
| DIOR objects below 16 / 32 px | 11.96% / 38.77% |
| DOTAv2 objects below 16 / 32 px | 44.69% / 77.10% |
| Coverage+canvas at fixed e | 0.61–4.54 AP |
| Coverage+scale as-run | 11.1–23.8 AP |
| Constant fill black − gray | −0.80 / −0.85 / +0.13 / −0.99 AP |
| Training band at 1280 px, exact two-seed mean (Grounding DINO) | 4.64 AP |
| Training band at 1280 px, YOLO-World v8s (YW-1152 − YW-800) | +12.1 AP (50.2 vs 38.1) |
| D1−D0 at 1280, archived seed-1 pair | 5.28 AP, 95% CI [2.28, 6.38] |
| DOTAv2 maxDets 100→300, 300-prediction dump | +1.40 AP, 95% CI [1.03, 1.87] |
| FAIR1M true LAE-1M zero-shot | 34.39 AP |
| VisDrone validation / test | 1.42 / 2.62 AP |

Bootstrap intervals are image-level, 1,000 resamples, and characterize image
sampling uncertainty, not training-seed variance.
