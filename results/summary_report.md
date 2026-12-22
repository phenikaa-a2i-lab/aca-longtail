# Real MedMNIST+ Double-Control Causal Attribution Summary

| Cell | m(W) | m(I) | m(P) | m(U_tail) | T=W-I | S_perm | S_tail | L_tail | G_I(0.08) | G_P(0.08) | Oracle ΔI | p_Holm(S_tail) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `breastmnist_224_resnet18_weighted_ce_both_native_ks0.05` | 0.786 | 0.000 | 0.746 | 0.754 | +0.786 | +0.746 | +0.754 | +0.032 | +1.000 | -0.032 | +1.000 | 0.0105 |
| `breastmnist_224_resnet18_weighted_ce_noise_only_native_ks0.20` | 0.786 | 0.000 | 0.730 | 0.008 | +0.786 | +0.730 | +0.008 | +0.778 | +0.000 | -0.066 | +1.000 | 1.0000 |
| `breastmnist_28_small_cnn_weighted_ce_both_native_ks0.05` | 0.778 | 0.000 | 0.849 | 0.944 | +0.778 | +0.849 | +0.944 | -0.167 | +1.000 | -0.076 | +1.000 | 0.0105 |
| `breastmnist_28_small_cnn_weighted_ce_noise_only_native_ks0.20` | 0.778 | 0.000 | 0.833 | 0.960 | +0.778 | +0.833 | +0.960 | -0.183 | +0.021 | +0.088 | +1.000 | 0.0105 |
| `dermamnist_224_resnet18_balanced_softmax_both_native_ks0.05` | 0.779 | 0.000 | 0.779 | 0.384 | +0.779 | +0.779 | +0.384 | +0.395 | +0.998 | +0.061 | +0.965 | 0.0105 |
| `dermamnist_224_resnet18_unweighted_ce_noise_only_native_ks0.20` | 0.672 | 0.019 | 0.625 | 0.041 | +0.653 | +0.606 | +0.022 | +0.631 | +0.035 | +0.005 | +0.938 | 1.0000 |
| `dermamnist_224_resnet18_weighted_ce_both_native_ks0.05` | 0.737 | 0.021 | 0.747 | 0.405 | +0.716 | +0.727 | +0.385 | +0.331 | +0.998 | +0.026 | +0.965 | 0.0105 |
| `dermamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05` | 0.737 | 0.762 | 0.770 | 0.784 | -0.025 | +0.008 | +0.023 | -0.048 | +0.047 | -0.008 | +0.000 | 1.0000 |
| `dermamnist_224_resnet18_weighted_ce_noise_only_native_ks0.05` | 0.737 | 0.005 | 0.779 | 0.432 | +0.732 | +0.774 | +0.427 | +0.305 | +0.995 | +0.021 | +0.967 | 0.0105 |
| `dermamnist_224_resnet18_weighted_ce_noise_only_native_ks0.20` | 0.737 | 0.085 | 0.750 | 0.027 | +0.652 | +0.665 | -0.058 | +0.710 | +0.005 | +0.009 | +0.897 | 0.0105 |
| `dermamnist_224_resnet18_weighted_ce_noise_only_rho20_ks0.20` | 0.742 | 0.012 | 0.787 | 0.336 | +0.729 | +0.774 | +0.324 | +0.405 | +0.149 | +0.009 | +0.972 | 0.0105 |
| `dermamnist_28_small_cnn_balanced_softmax_both_native_ks0.05` | 0.627 | 0.000 | 0.622 | 0.351 | +0.627 | +0.622 | +0.351 | +0.276 | +1.000 | +0.065 | +0.884 | 0.0105 |
| `dermamnist_28_small_cnn_weighted_ce_both_native_ks0.05` | 0.646 | 0.000 | 0.625 | 0.473 | +0.646 | +0.625 | +0.473 | +0.173 | +0.999 | +0.065 | +0.928 | 0.0105 |
| `dermamnist_28_small_cnn_weighted_ce_flip_only_native_ks0.05` | 0.646 | 0.601 | 0.582 | 0.597 | +0.045 | -0.018 | -0.004 | +0.049 | +0.188 | +0.180 | +0.000 | 1.0000 |
| `dermamnist_28_small_cnn_weighted_ce_noise_only_native_ks0.05` | 0.646 | 0.000 | 0.608 | 0.499 | +0.646 | +0.608 | +0.499 | +0.146 | +1.000 | +0.066 | +0.897 | 0.0105 |
| `dermamnist_28_small_cnn_weighted_ce_noise_only_native_ks0.20` | 0.646 | 0.000 | 0.618 | 0.059 | +0.646 | +0.618 | +0.059 | +0.587 | +0.192 | +0.005 | +0.904 | 0.0105 |
| `pneumoniamnist_224_resnet18_weighted_ce_both_native_ks0.05` | 0.746 | 0.000 | 0.803 | 0.675 | +0.746 | +0.803 | +0.675 | +0.071 | +1.000 | -0.002 | +1.000 | 0.0105 |
| `pneumoniamnist_224_resnet18_weighted_ce_flip_only_native_ks0.05` | 0.746 | 0.748 | 0.755 | 0.742 | -0.001 | +0.007 | -0.006 | +0.004 | +0.021 | -0.003 | +0.000 | 1.0000 |
| `pneumoniamnist_224_resnet18_weighted_ce_noise_only_native_ks0.20` | 0.746 | 0.000 | 0.728 | 0.241 | +0.746 | +0.728 | +0.241 | +0.506 | +0.081 | -0.003 | +1.000 | 0.0105 |
| `pneumoniamnist_28_small_cnn_weighted_ce_both_native_ks0.05` | 0.655 | 0.000 | 0.671 | 0.274 | +0.655 | +0.671 | +0.274 | +0.382 | +1.000 | +0.017 | +1.000 | 0.0105 |
| `pneumoniamnist_28_small_cnn_weighted_ce_noise_only_native_ks0.20` | 0.655 | 0.000 | 0.677 | 0.207 | +0.655 | +0.677 | +0.207 | +0.449 | +0.003 | +0.007 | +1.000 | 0.0105 |
