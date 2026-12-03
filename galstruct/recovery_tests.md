# 1-arm recovery tests (synthetic data, --fit / VI)

True: az0=1.257, pitch=0.244, sigmaV=5.0, sigma_arm_plane=0.50,
sigma_arm_height=0.050, warp_amp=0.020, warp_off=-0.50

| Param | True | A: 32k, small net | B: 131k, small net | C: B + matched GRM | D: C + bigger net (50x5) |
|---|---|---|---|---|---|
| az0 | 1.257 | ~1.24 low | ~1.25 | 1.255, 1.235, 1.247 | 1.249, 1.249, 1.269 |
| pitch | 0.244 | ~0.248 high | ~0.247 | 0.244, 0.242, 0.245 ✅ | 0.244, 0.245, 0.244 ✅ |
| sigmaV | 5.0 | scatters ✅ | scatters ✅ | 5.4, 4.8, 5.9 | 5.26, 5.54, 5.67 (high) |
| sigma_arm_plane | 0.50 | ~0.42 low | ~0.40 low | 0.42, 0.37, 0.25 | 0.36, 0.29, 0.21 (worse) |
| sigma_arm_height | 0.050 | ~0.052 | ~0.047 | ~0.048 | 0.050, 0.047, 0.051 ✅ |
| warp_amp | 0.020 | ~0.025 high | ~0.025 high | ~0.025 high | 0.022, 0.022, 0.022 ✅ |
| warp_off | -0.50 | ~-0.58 low | ~-0.44 high | ~-0.41 high | -0.500, -0.506, -0.506 ✅ |

## Findings
- A to B: more simulations didn't fix sigma_arm_plane or warp_amp, so data size isn't the limit.
- B to C: synthetic data used default grm_params, not the --fixed values. Matching them fixed pitch.
  -> Code fix needed: synthetic mode should use --fixed values automatically.
- C to D: bigger network fixed both warp params, so they were network-capacity limited.
- sigma_arm_plane and sigmaV trade off (low plane width comes with high sigmaV).
  In the l-v plot, widening the arm in longitude looks like widening it in velocity.
- VI reports sd ~0.04 for sigma_arm_plane but the means range 0.21-0.36 across datasets,
  so VI uncertainties are too narrow (it can't represent the correlation).

## Next
- NUTS on one dataset (nuts_run1.pkl): check the sigma_arm_plane/sigmaV correlation and
  whether the truth falls inside the posterior.