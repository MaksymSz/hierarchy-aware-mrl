# Benchmark comparison

588 (embedder, reduction, classifier, width) combinations, up to 3 seed(s) each; metrics are test-split means over seeds. Hyper-parameters were chosen on the validation split only.

## Top configurations by test macro-F1

| embedder | reduction | classifier | dim | test_macro_f1 | test_accuracy | test_top3_accuracy | test_group_accuracy | val_score |
|---|---|---|---|---|---|---|---|---|
| gte_base | prefix | logreg | 768 | 0.4759 | 0.6188 | 0.8749 | 0.8873 | 0.4687 |
| gte_base | pca | logreg | 768 | 0.4700 | 0.6056 | 0.8676 | 0.8847 | 0.4806 |
| gte_base | pca | logreg | 512 | 0.4685 | 0.6045 | 0.8672 | 0.8847 | 0.4773 |
| gte_base | pca | logreg | 384 | 0.4665 | 0.6005 | 0.8654 | 0.8836 | 0.4760 |
| gte_base | prefix | logreg | 512 | 0.4649 | 0.6082 | 0.8687 | 0.8833 | 0.4663 |
| gte_base | pca | mlp | 768 | 0.4644 | 0.6766 | 0.8895 | 0.9090 | 0.4355 |
| gte_base | prefix | hier_topdown_logreg | 768 | 0.4597 | 0.6023 | 0.8581 | 0.8661 | 0.4634 |
| gte_base | pca | logreg | 256 | 0.4588 | 0.5918 | 0.8643 | 0.8814 | 0.4650 |
| mpnet | pca | logreg | 384 | 0.4571 | 0.5936 | 0.8588 | 0.8829 | 0.4462 |
| mpnet | prefix | mlp | 768 | 0.4571 | 0.6599 | 0.8847 | 0.9075 | 0.4404 |
| gte_base | prefix | mlp | 768 | 0.4545 | 0.6636 | 0.8843 | 0.9058 | 0.4407 |
| mpnet | pca | hier_topdown_logreg | 512 | 0.4538 | 0.5830 | 0.8457 | 0.8668 | 0.4520 |
| mpnet | pca | logreg | 256 | 0.4537 | 0.5914 | 0.8588 | 0.8822 | 0.4444 |
| gte_base | prefix | logreg | 384 | 0.4534 | 0.5947 | 0.8614 | 0.8807 | 0.4653 |
| gte_base | pca | mlp | 512 | 0.4528 | 0.6682 | 0.8875 | 0.9070 | 0.4361 |

## Classifier chosen on validation, per embedder and width

| embedder | reduction | dim | classifier | val_score | test_macro_f1 | test_accuracy | test_group_accuracy |
|---|---|---|---|---|---|---|---|
| bow_svd | prefix | 32 | mlp | 0.1493 | 0.1582 | 0.3941 | 0.8516 |
| bow_svd | prefix | 64 | mlp | 0.2093 | 0.1920 | 0.4408 | 0.8694 |
| bow_svd | prefix | 128 | mlp | 0.2270 | 0.2318 | 0.4838 | 0.8771 |
| bow_svd | prefix | 256 | hier_topdown_logreg | 0.2610 | 0.2734 | 0.4214 | 0.8223 |
| bow_svd | prefix | 384 | logreg | 0.2886 | 0.2891 | 0.4761 | 0.8501 |
| bow_svd | prefix | 512 | logreg | 0.2990 | 0.3096 | 0.4761 | 0.8482 |
| ckpt_baseline | pca | 32 | hier_topdown_logreg | 0.2875 | 0.2730 | 0.4495 | 0.8377 |
| ckpt_baseline | pca | 64 | hier_topdown_logreg | 0.2959 | 0.2815 | 0.4655 | 0.8460 |
| ckpt_baseline | pca | 128 | knn | 0.2969 | 0.2821 | 0.4867 | 0.8709 |
| ckpt_baseline | pca | 256 | logreg | 0.3019 | 0.2868 | 0.4860 | 0.8665 |
| ckpt_baseline | pca | 384 | knn | 0.2995 | 0.2851 | 0.4881 | 0.8709 |
| ckpt_baseline | pca | 512 | knn | 0.3002 | 0.2861 | 0.4860 | 0.8705 |
| ckpt_baseline | prefix | 32 | logreg | 0.2620 | 0.2491 | 0.4086 | 0.8256 |
| ckpt_baseline | prefix | 64 | mlp | 0.2677 | 0.2633 | 0.4737 | 0.8588 |
| ckpt_baseline | prefix | 128 | logreg | 0.2832 | 0.2772 | 0.4495 | 0.8486 |
| ckpt_baseline | prefix | 256 | logreg | 0.2849 | 0.2824 | 0.4633 | 0.8522 |
| ckpt_baseline | prefix | 384 | hier_topdown_logreg | 0.2977 | 0.2905 | 0.4805 | 0.8643 |
| ckpt_baseline | prefix | 512 | logreg | 0.2972 | 0.2842 | 0.4860 | 0.8679 |
| ckpt_hierarchy_mrl | prefix | 32 | random_forest | 0.2894 | 0.2733 | 0.4655 | 0.8649 |
| ckpt_hierarchy_mrl | prefix | 64 | mlp | 0.2967 | 0.2768 | 0.5074 | 0.8809 |
| ckpt_hierarchy_mrl | prefix | 128 | logreg | 0.3048 | 0.2814 | 0.4619 | 0.8606 |
| ckpt_hierarchy_mrl | prefix | 256 | logreg | 0.3093 | 0.2851 | 0.4644 | 0.8563 |
| ckpt_hierarchy_mrl | prefix | 384 | hier_topdown_logreg | 0.3139 | 0.2856 | 0.4721 | 0.8595 |
| ckpt_hierarchy_mrl | prefix | 512 | hier_topdown_logreg | 0.3163 | 0.2915 | 0.4761 | 0.8606 |
| gte_base | pca | 32 | logreg | 0.3995 | 0.3967 | 0.5239 | 0.8519 |
| gte_base | pca | 64 | logreg | 0.4296 | 0.4421 | 0.5586 | 0.8661 |
| gte_base | pca | 128 | logreg | 0.4548 | 0.4473 | 0.5863 | 0.8767 |
| gte_base | pca | 256 | logreg | 0.4650 | 0.4588 | 0.5918 | 0.8814 |
| gte_base | pca | 384 | logreg | 0.4760 | 0.4665 | 0.6005 | 0.8836 |
| gte_base | pca | 512 | logreg | 0.4773 | 0.4685 | 0.6045 | 0.8847 |
| gte_base | pca | 768 | logreg | 0.4806 | 0.4700 | 0.6056 | 0.8847 |
| gte_base | prefix | 32 | mlp | 0.2453 | 0.2438 | 0.4599 | 0.8268 |
| gte_base | prefix | 64 | logreg | 0.3445 | 0.3184 | 0.4498 | 0.8154 |
| gte_base | prefix | 128 | logreg | 0.4180 | 0.3818 | 0.5217 | 0.8563 |
| gte_base | prefix | 256 | logreg | 0.4456 | 0.4338 | 0.5596 | 0.8730 |
| gte_base | prefix | 384 | logreg | 0.4653 | 0.4534 | 0.5947 | 0.8807 |
| gte_base | prefix | 512 | hier_topdown_logreg | 0.4685 | 0.4398 | 0.5885 | 0.8625 |
| gte_base | prefix | 768 | logreg | 0.4687 | 0.4759 | 0.6188 | 0.8873 |
| minilm | pca | 32 | mlp | 0.3756 | 0.3800 | 0.6063 | 0.8975 |
| minilm | pca | 64 | knn | 0.3901 | 0.3795 | 0.6348 | 0.9033 |
| minilm | pca | 128 | logreg | 0.4121 | 0.4077 | 0.5505 | 0.8683 |
| minilm | pca | 256 | logreg | 0.4347 | 0.4217 | 0.5677 | 0.8738 |
| minilm | pca | 384 | logreg | 0.4447 | 0.4266 | 0.5695 | 0.8749 |
| minilm | prefix | 32 | mlp | 0.2735 | 0.2857 | 0.4975 | 0.8407 |
| minilm | prefix | 64 | logreg | 0.3396 | 0.3350 | 0.4663 | 0.8249 |
| minilm | prefix | 128 | logreg | 0.3811 | 0.3998 | 0.5363 | 0.8592 |
| minilm | prefix | 256 | logreg | 0.4197 | 0.4188 | 0.5626 | 0.8749 |
| minilm | prefix | 384 | logreg | 0.4367 | 0.4202 | 0.5659 | 0.8738 |
| mpnet | pca | 32 | mlp | 0.3975 | 0.4011 | 0.6343 | 0.9068 |
| mpnet | pca | 64 | mlp | 0.4240 | 0.4374 | 0.6487 | 0.9088 |
| mpnet | pca | 128 | hier_topdown_logreg | 0.4324 | 0.4283 | 0.5593 | 0.8599 |
| mpnet | pca | 256 | hier_topdown_logreg | 0.4475 | 0.4268 | 0.5830 | 0.8563 |
| mpnet | pca | 384 | hier_topdown_logreg | 0.4551 | 0.4487 | 0.5783 | 0.8628 |
| mpnet | pca | 512 | hier_topdown_logreg | 0.4520 | 0.4538 | 0.5830 | 0.8668 |
| mpnet | pca | 768 | hier_topdown_logreg | 0.4576 | 0.4376 | 0.5980 | 0.8719 |
| mpnet | prefix | 32 | mlp | 0.3108 | 0.3236 | 0.5286 | 0.8470 |
| mpnet | prefix | 64 | mlp | 0.3757 | 0.3857 | 0.5973 | 0.8864 |
| mpnet | prefix | 128 | logreg | 0.4185 | 0.4043 | 0.5480 | 0.8621 |
| mpnet | prefix | 256 | logreg | 0.4489 | 0.4307 | 0.5731 | 0.8760 |
| mpnet | prefix | 384 | logreg | 0.4499 | 0.4421 | 0.5856 | 0.8800 |
| mpnet | prefix | 512 | logreg | 0.4578 | 0.4496 | 0.5903 | 0.8836 |
| mpnet | prefix | 768 | logreg | 0.4572 | 0.4500 | 0.6144 | 0.8876 |
| tfidf_svd | prefix | 32 | logreg | 0.2539 | 0.2458 | 0.3761 | 0.8096 |
| tfidf_svd | prefix | 64 | mlp | 0.2880 | 0.2916 | 0.5441 | 0.8848 |
| tfidf_svd | prefix | 128 | mlp | 0.3149 | 0.3271 | 0.5722 | 0.8944 |
| tfidf_svd | prefix | 256 | logreg | 0.3368 | 0.3553 | 0.4991 | 0.8479 |
| tfidf_svd | prefix | 384 | logreg | 0.3519 | 0.3710 | 0.5195 | 0.8555 |
| tfidf_svd | prefix | 512 | logreg | 0.3636 | 0.3830 | 0.5290 | 0.8654 |
| w2v_cbow | pca | 32 | logreg | 0.2373 | 0.2245 | 0.3448 | 0.8070 |
| w2v_cbow | pca | 64 | logreg | 0.2610 | 0.2518 | 0.3823 | 0.8216 |
| w2v_cbow | pca | 128 | mlp | 0.2778 | 0.2751 | 0.5224 | 0.8859 |
| w2v_cbow | pca | 256 | mlp | 0.2842 | 0.2838 | 0.5322 | 0.8913 |
| w2v_cbow | pca | 384 | mlp | 0.2843 | 0.2867 | 0.5330 | 0.8906 |
| w2v_cbow | pca | 512 | mlp | 0.2817 | 0.2838 | 0.5295 | 0.8850 |
| w2v_cbow | prefix | 32 | hier_topdown_logreg | 0.1834 | 0.1756 | 0.2671 | 0.7351 |
| w2v_cbow | prefix | 64 | mlp | 0.2351 | 0.2267 | 0.4637 | 0.8749 |
| w2v_cbow | prefix | 128 | logreg | 0.2604 | 0.2564 | 0.3831 | 0.8172 |
| w2v_cbow | prefix | 256 | hier_topdown_logreg | 0.2701 | 0.2629 | 0.3896 | 0.8114 |
| w2v_cbow | prefix | 384 | hier_topdown_logreg | 0.2833 | 0.2632 | 0.3951 | 0.8161 |
| w2v_cbow | prefix | 512 | hier_topdown_logreg | 0.2809 | 0.2619 | 0.3944 | 0.8143 |
| w2v_skipgram | pca | 32 | mlp | 0.3244 | 0.3261 | 0.5592 | 0.8980 |
| w2v_skipgram | pca | 64 | mlp | 0.3360 | 0.3339 | 0.5686 | 0.8946 |
| w2v_skipgram | pca | 128 | hier_topdown_logreg | 0.3447 | 0.3445 | 0.4746 | 0.8486 |
| w2v_skipgram | pca | 256 | hier_topdown_logreg | 0.3545 | 0.3631 | 0.5075 | 0.8479 |
| w2v_skipgram | pca | 384 | hier_topdown_logreg | 0.3585 | 0.3605 | 0.4914 | 0.8515 |
| w2v_skipgram | pca | 512 | hier_topdown_logreg | 0.3616 | 0.3607 | 0.4907 | 0.8519 |
| w2v_skipgram | prefix | 32 | logreg | 0.2091 | 0.2167 | 0.3138 | 0.7625 |
| w2v_skipgram | prefix | 64 | logreg | 0.2727 | 0.2721 | 0.3893 | 0.8092 |
| w2v_skipgram | prefix | 128 | logreg | 0.3156 | 0.3153 | 0.4400 | 0.8413 |
| w2v_skipgram | prefix | 256 | logreg | 0.3383 | 0.3470 | 0.4823 | 0.8566 |
| w2v_skipgram | prefix | 384 | hier_topdown_logreg | 0.3521 | 0.3579 | 0.4896 | 0.8486 |
| w2v_skipgram | prefix | 512 | hier_topdown_logreg | 0.3609 | 0.3630 | 0.4940 | 0.8508 |

## Macro-F1 by width: `hier_topdown_logreg`

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.1438 | 0.1861 | 0.2329 | 0.2734 | 0.2999 | 0.3106 |  |
| ckpt_baseline / pca | 0.2730 | 0.2815 | 0.2847 | 0.2872 | 0.2883 | 0.2875 |  |
| ckpt_baseline / prefix | 0.2427 | 0.2585 | 0.2672 | 0.2710 | 0.2905 | 0.2824 |  |
| ckpt_hierarchy_mrl / prefix | 0.2688 | 0.2799 | 0.2793 | 0.2795 | 0.2856 | 0.2915 |  |
| gte_base / pca | 0.3875 | 0.4283 | 0.4330 | 0.4424 | 0.4472 | 0.4460 | 0.4493 |
| gte_base / prefix | 0.2011 | 0.3022 | 0.3711 | 0.4152 | 0.4341 | 0.4398 | 0.4597 |
| minilm / pca | 0.3471 | 0.3693 | 0.4009 | 0.4110 | 0.4143 |  |  |
| minilm / prefix | 0.2313 | 0.3148 | 0.3786 | 0.3977 | 0.4175 |  |  |
| mpnet / pca | 0.3722 | 0.4149 | 0.4283 | 0.4268 | 0.4487 | 0.4538 | 0.4376 |
| mpnet / prefix | 0.2456 | 0.3396 | 0.3867 | 0.4248 | 0.4265 | 0.4304 | 0.4324 |
| tfidf_svd / prefix | 0.2473 | 0.2797 | 0.3208 | 0.3603 | 0.3661 | 0.3838 |  |
| w2v_cbow / pca | 0.2166 | 0.2439 | 0.2636 | 0.2664 | 0.2675 | 0.2674 |  |
| w2v_cbow / prefix | 0.1756 | 0.2169 | 0.2469 | 0.2629 | 0.2632 | 0.2619 |  |
| w2v_skipgram / pca | 0.2876 | 0.3340 | 0.3445 | 0.3631 | 0.3605 | 0.3607 |  |
| w2v_skipgram / prefix | 0.2149 | 0.2682 | 0.3153 | 0.3338 | 0.3579 | 0.3630 |  |

## Macro-F1 by width: `knn`

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.1226 | 0.1328 | 0.1486 | 0.1709 | 0.1794 | 0.2078 |  |
| ckpt_baseline / pca | 0.2790 | 0.2831 | 0.2821 | 0.2841 | 0.2851 | 0.2861 |  |
| ckpt_baseline / prefix | 0.2419 | 0.2535 | 0.2702 | 0.2593 | 0.2858 | 0.2821 |  |
| ckpt_hierarchy_mrl / prefix | 0.2648 | 0.2753 | 0.2843 | 0.2765 | 0.2787 | 0.2819 |  |
| gte_base / pca | 0.3700 | 0.4080 | 0.4165 | 0.4363 | 0.4362 | 0.4377 | 0.4399 |
| gte_base / prefix | 0.1933 | 0.3147 | 0.3928 | 0.4009 | 0.4317 | 0.4335 | 0.4292 |
| minilm / pca | 0.3373 | 0.3795 | 0.4044 | 0.4141 | 0.4080 |  |  |
| minilm / prefix | 0.2383 | 0.3305 | 0.3570 | 0.3919 | 0.3939 |  |  |
| mpnet / pca | 0.3683 | 0.4085 | 0.4042 | 0.4280 | 0.4357 | 0.4369 | 0.4332 |
| mpnet / prefix | 0.2724 | 0.3672 | 0.4079 | 0.4192 | 0.4268 | 0.4406 | 0.4404 |
| tfidf_svd / prefix | 0.2020 | 0.2158 | 0.2415 | 0.2759 | 0.2859 | 0.2991 |  |
| w2v_cbow / pca | 0.1714 | 0.1707 | 0.1733 | 0.1741 | 0.1735 | 0.1735 |  |
| w2v_cbow / prefix | 0.1252 | 0.1649 | 0.1684 | 0.1851 | 0.1900 | 0.1963 |  |
| w2v_skipgram / pca | 0.2614 | 0.2780 | 0.2812 | 0.2962 | 0.2908 | 0.2913 |  |
| w2v_skipgram / prefix | 0.1681 | 0.2311 | 0.2435 | 0.2612 | 0.2577 | 0.2714 |  |

## Macro-F1 by width: `logreg`

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.1488 | 0.1845 | 0.2268 | 0.2699 | 0.2891 | 0.3096 |  |
| ckpt_baseline / pca | 0.2942 | 0.2843 | 0.2939 | 0.2868 | 0.2940 | 0.2852 |  |
| ckpt_baseline / prefix | 0.2491 | 0.2644 | 0.2772 | 0.2824 | 0.2949 | 0.2842 |  |
| ckpt_hierarchy_mrl / prefix | 0.2723 | 0.2753 | 0.2814 | 0.2851 | 0.2890 | 0.2942 |  |
| gte_base / pca | 0.3967 | 0.4421 | 0.4473 | 0.4588 | 0.4665 | 0.4685 | 0.4700 |
| gte_base / prefix | 0.2236 | 0.3184 | 0.3818 | 0.4338 | 0.4534 | 0.4649 | 0.4759 |
| minilm / pca | 0.3600 | 0.3938 | 0.4077 | 0.4217 | 0.4266 |  |  |
| minilm / prefix | 0.2491 | 0.3350 | 0.3998 | 0.4188 | 0.4202 |  |  |
| mpnet / pca | 0.3859 | 0.4198 | 0.4301 | 0.4537 | 0.4571 | 0.4451 | 0.4470 |
| mpnet / prefix | 0.2793 | 0.3617 | 0.4043 | 0.4307 | 0.4421 | 0.4496 | 0.4500 |
| tfidf_svd / prefix | 0.2458 | 0.2886 | 0.3173 | 0.3553 | 0.3710 | 0.3830 |  |
| w2v_cbow / pca | 0.2245 | 0.2518 | 0.2628 | 0.2677 | 0.2698 | 0.2708 |  |
| w2v_cbow / prefix | 0.1857 | 0.2238 | 0.2564 | 0.2613 | 0.2688 | 0.2648 |  |
| w2v_skipgram / pca | 0.3121 | 0.3354 | 0.3536 | 0.3547 | 0.3724 | 0.3646 |  |
| w2v_skipgram / prefix | 0.2167 | 0.2721 | 0.3153 | 0.3470 | 0.3626 | 0.3643 |  |

## Macro-F1 by width: `mlp`

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.1582 | 0.1920 | 0.2318 | 0.2603 | 0.2651 | 0.2804 |  |
| ckpt_baseline / pca | 0.2882 | 0.2852 | 0.2857 | 0.2816 | 0.2841 | 0.2828 |  |
| ckpt_baseline / prefix | 0.2538 | 0.2633 | 0.2772 | 0.2679 | 0.2849 | 0.2768 |  |
| ckpt_hierarchy_mrl / prefix | 0.2709 | 0.2768 | 0.2751 | 0.2739 | 0.2836 | 0.2719 |  |
| gte_base / pca | 0.4093 | 0.4237 | 0.4436 | 0.4320 | 0.4479 | 0.4528 | 0.4644 |
| gte_base / prefix | 0.2438 | 0.3304 | 0.3894 | 0.4083 | 0.4402 | 0.4448 | 0.4545 |
| minilm / pca | 0.3800 | 0.4136 | 0.4187 | 0.4146 | 0.4143 |  |  |
| minilm / prefix | 0.2857 | 0.3405 | 0.3854 | 0.4147 | 0.4293 |  |  |
| mpnet / pca | 0.4011 | 0.4374 | 0.4375 | 0.4480 | 0.4390 | 0.4522 | 0.4497 |
| mpnet / prefix | 0.3236 | 0.3857 | 0.4100 | 0.4237 | 0.4449 | 0.4412 | 0.4571 |
| tfidf_svd / prefix | 0.2623 | 0.2916 | 0.3271 | 0.3373 | 0.3547 | 0.3405 |  |
| w2v_cbow / pca | 0.2411 | 0.2540 | 0.2751 | 0.2838 | 0.2867 | 0.2838 |  |
| w2v_cbow / prefix | 0.1847 | 0.2267 | 0.2601 | 0.2632 | 0.2726 | 0.2702 |  |
| w2v_skipgram / pca | 0.3261 | 0.3339 | 0.3515 | 0.3545 | 0.3580 | 0.3675 |  |
| w2v_skipgram / prefix | 0.1900 | 0.2657 | 0.3070 | 0.3368 | 0.3488 | 0.3482 |  |

## Macro-F1 by width: `nearest_centroid`

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.1472 | 0.1827 | 0.2222 | 0.2625 | 0.2842 | 0.2994 |  |
| ckpt_baseline / pca | 0.2754 | 0.2754 | 0.2785 | 0.2795 | 0.2811 | 0.2819 |  |
| ckpt_baseline / prefix | 0.2242 | 0.2404 | 0.2407 | 0.2472 | 0.2766 | 0.2765 |  |
| ckpt_hierarchy_mrl / prefix | 0.2500 | 0.2589 | 0.2574 | 0.2678 | 0.2764 | 0.2707 |  |
| gte_base / pca | 0.3776 | 0.4202 | 0.4328 | 0.4256 | 0.4274 | 0.4242 | 0.4241 |
| gte_base / prefix | 0.2164 | 0.3168 | 0.3872 | 0.4249 | 0.4274 | 0.4299 | 0.4342 |
| minilm / pca | 0.3636 | 0.3950 | 0.3991 | 0.4041 | 0.4070 |  |  |
| minilm / prefix | 0.2402 | 0.3174 | 0.3685 | 0.3965 | 0.4070 |  |  |
| mpnet / pca | 0.3668 | 0.3999 | 0.4091 | 0.4167 | 0.4196 | 0.4207 | 0.4215 |
| mpnet / prefix | 0.2623 | 0.3495 | 0.3741 | 0.4069 | 0.4062 | 0.4197 | 0.4226 |
| tfidf_svd / prefix | 0.2426 | 0.2795 | 0.3088 | 0.3308 | 0.3430 | 0.3556 |  |
| w2v_cbow / pca | 0.1914 | 0.2052 | 0.2099 | 0.2112 | 0.2112 | 0.2112 |  |
| w2v_cbow / prefix | 0.1443 | 0.1732 | 0.1803 | 0.1948 | 0.1995 | 0.2014 |  |
| w2v_skipgram / pca | 0.2597 | 0.2819 | 0.2947 | 0.3023 | 0.2985 | 0.2998 |  |
| w2v_skipgram / prefix | 0.1971 | 0.2466 | 0.2696 | 0.2906 | 0.2968 | 0.2963 |  |

## Macro-F1 by width: `random_forest`

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.1373 | 0.1317 | 0.1339 | 0.1434 | 0.1389 | 0.1398 |  |
| ckpt_baseline / pca | 0.2730 | 0.2805 | 0.2798 | 0.2803 | 0.2828 | 0.2797 |  |
| ckpt_baseline / prefix | 0.2461 | 0.2561 | 0.2626 | 0.2673 | 0.2834 | 0.2816 |  |
| ckpt_hierarchy_mrl / prefix | 0.2733 | 0.2855 | 0.2811 | 0.2840 | 0.2815 | 0.2842 |  |
| gte_base / pca | 0.3880 | 0.4154 | 0.4115 | 0.4028 | 0.4014 | 0.3903 | 0.3826 |
| gte_base / prefix | 0.1843 | 0.2681 | 0.3121 | 0.3437 | 0.3635 | 0.3766 | 0.3831 |
| minilm / pca | 0.3487 | 0.3694 | 0.3723 | 0.3612 | 0.3567 |  |  |
| minilm / prefix | 0.2208 | 0.2775 | 0.3101 | 0.3569 | 0.3779 |  |  |
| mpnet / pca | 0.3914 | 0.4164 | 0.4096 | 0.4239 | 0.4124 | 0.4018 | 0.4082 |
| mpnet / prefix | 0.2691 | 0.3349 | 0.3778 | 0.3880 | 0.4102 | 0.4071 | 0.4083 |
| tfidf_svd / prefix | 0.2372 | 0.2577 | 0.2657 | 0.2590 | 0.2542 | 0.2558 |  |
| w2v_cbow / pca | 0.2008 | 0.1973 | 0.1894 | 0.1831 | 0.1851 | 0.1841 |  |
| w2v_cbow / prefix | 0.1489 | 0.1721 | 0.1873 | 0.2030 | 0.2072 | 0.2039 |  |
| w2v_skipgram / pca | 0.2871 | 0.3064 | 0.2939 | 0.2715 | 0.2720 | 0.2452 |  |
| w2v_skipgram / prefix | 0.1935 | 0.2328 | 0.2580 | 0.2687 | 0.2817 | 0.2849 |  |

## Matryoshka retention (macro-F1 at d / macro-F1 at widest d), mean over classifiers

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.5953 | 0.6785 | 0.7875 | 0.9008 | 0.9418 | 1.0000 |  |
| ckpt_baseline / pca | 0.9881 | 0.9923 | 1.0009 | 0.9978 | 1.0071 | 1.0000 |  |
| ckpt_baseline / prefix | 0.8659 | 0.9125 | 0.9474 | 0.9472 | 1.0194 | 1.0000 |  |
| ckpt_hierarchy_mrl / prefix | 0.9447 | 0.9754 | 0.9792 | 0.9841 | 1.0010 | 1.0000 |  |
| gte_base / pca | 0.8890 | 0.9684 | 0.9856 | 0.9899 | 1.0002 | 0.9966 | 1.0000 |
| gte_base / prefix | 0.4789 | 0.7026 | 0.8479 | 0.9204 | 0.9673 | 0.9825 | 1.0000 |
| minilm / pca | 0.8828 | 0.9582 | 0.9916 | 1.0003 | 1.0000 |  |  |
| minilm / prefix | 0.5986 | 0.7829 | 0.8981 | 0.9714 | 1.0000 |  |  |
| mpnet / pca | 0.8809 | 0.9620 | 0.9701 | 1.0003 | 1.0060 | 1.0049 | 1.0000 |
| mpnet / prefix | 0.6325 | 0.8190 | 0.9044 | 0.9553 | 0.9796 | 0.9918 | 1.0000 |
| tfidf_svd / prefix | 0.7236 | 0.8089 | 0.8900 | 0.9537 | 0.9798 | 1.0000 |  |
| w2v_cbow / pca | 0.9123 | 0.9606 | 0.9912 | 0.9972 | 1.0021 | 1.0000 |  |
| w2v_cbow / prefix | 0.6900 | 0.8428 | 0.9243 | 0.9785 | 1.0007 | 1.0000 |  |
| w2v_skipgram / pca | 0.9124 | 0.9830 | 1.0046 | 1.0126 | 1.0163 | 1.0000 |  |
| w2v_skipgram / prefix | 0.6161 | 0.7917 | 0.8881 | 0.9543 | 0.9872 | 1.0000 |  |

## Smallest width keeping 95% of full-width macro-F1

| embedder | reduction | classifier | d95 |
|---|---|---|---|
| bow_svd | prefix | hier_topdown_logreg | 384 |
| bow_svd | prefix | knn | 512 |
| bow_svd | prefix | logreg | 512 |
| bow_svd | prefix | mlp | 512 |
| bow_svd | prefix | nearest_centroid | 512 |
| bow_svd | prefix | random_forest | 32 |
| ckpt_baseline | pca | hier_topdown_logreg | 64 |
| ckpt_baseline | pca | knn | 32 |
| ckpt_baseline | pca | logreg | 32 |
| ckpt_baseline | pca | mlp | 32 |
| ckpt_baseline | pca | nearest_centroid | 32 |
| ckpt_baseline | pca | random_forest | 32 |
| ckpt_baseline | prefix | hier_topdown_logreg | 256 |
| ckpt_baseline | prefix | knn | 128 |
| ckpt_baseline | prefix | logreg | 128 |
| ckpt_baseline | prefix | mlp | 64 |
| ckpt_baseline | prefix | nearest_centroid | 384 |
| ckpt_baseline | prefix | random_forest | 384 |
| ckpt_hierarchy_mrl | prefix | hier_topdown_logreg | 64 |
| ckpt_hierarchy_mrl | prefix | knn | 64 |
| ckpt_hierarchy_mrl | prefix | logreg | 128 |
| ckpt_hierarchy_mrl | prefix | mlp | 32 |
| ckpt_hierarchy_mrl | prefix | nearest_centroid | 64 |
| ckpt_hierarchy_mrl | prefix | random_forest | 32 |
| gte_base | pca | hier_topdown_logreg | 64 |
| gte_base | pca | knn | 256 |
| gte_base | pca | logreg | 128 |
| gte_base | pca | mlp | 128 |
| gte_base | pca | nearest_centroid | 64 |
| gte_base | pca | random_forest | 32 |
| gte_base | prefix | hier_topdown_logreg | 512 |
| gte_base | prefix | knn | 384 |
| gte_base | prefix | logreg | 384 |
| gte_base | prefix | mlp | 384 |
| gte_base | prefix | nearest_centroid | 256 |
| gte_base | prefix | random_forest | 512 |
| minilm | pca | hier_topdown_logreg | 128 |
| minilm | pca | knn | 128 |
| minilm | pca | logreg | 128 |
| minilm | pca | mlp | 64 |
| minilm | pca | nearest_centroid | 64 |
| minilm | pca | random_forest | 32 |
| minilm | prefix | hier_topdown_logreg | 256 |
| minilm | prefix | knn | 256 |
| minilm | prefix | logreg | 128 |
| minilm | prefix | mlp | 256 |
| minilm | prefix | nearest_centroid | 256 |
| minilm | prefix | random_forest | 384 |
| mpnet | pca | hier_topdown_logreg | 128 |
| mpnet | pca | knn | 256 |
| mpnet | pca | logreg | 128 |
| mpnet | pca | mlp | 64 |
| mpnet | pca | nearest_centroid | 128 |
| mpnet | pca | random_forest | 32 |
| mpnet | prefix | hier_topdown_logreg | 256 |
| mpnet | prefix | knn | 256 |
| mpnet | prefix | logreg | 256 |
| mpnet | prefix | mlp | 384 |
| mpnet | prefix | nearest_centroid | 256 |
| mpnet | prefix | random_forest | 256 |
| tfidf_svd | prefix | hier_topdown_logreg | 384 |
| tfidf_svd | prefix | knn | 384 |
| tfidf_svd | prefix | logreg | 384 |
| tfidf_svd | prefix | mlp | 128 |
| tfidf_svd | prefix | nearest_centroid | 384 |
| tfidf_svd | prefix | random_forest | 64 |
| w2v_cbow | pca | hier_topdown_logreg | 128 |
| w2v_cbow | pca | knn | 32 |
| w2v_cbow | pca | logreg | 128 |
| w2v_cbow | pca | mlp | 128 |
| w2v_cbow | pca | nearest_centroid | 64 |
| w2v_cbow | pca | random_forest | 32 |
| w2v_cbow | prefix | hier_topdown_logreg | 256 |
| w2v_cbow | prefix | knn | 384 |
| w2v_cbow | prefix | logreg | 128 |
| w2v_cbow | prefix | mlp | 128 |
| w2v_cbow | prefix | nearest_centroid | 256 |
| w2v_cbow | prefix | random_forest | 256 |
| w2v_skipgram | pca | hier_topdown_logreg | 128 |
| w2v_skipgram | pca | knn | 64 |
| w2v_skipgram | pca | logreg | 128 |
| w2v_skipgram | pca | mlp | 128 |
| w2v_skipgram | pca | nearest_centroid | 128 |
| w2v_skipgram | pca | random_forest | 32 |
| w2v_skipgram | prefix | hier_topdown_logreg | 384 |
| w2v_skipgram | prefix | knn | 256 |
| w2v_skipgram | prefix | logreg | 256 |
| w2v_skipgram | prefix | mlp | 256 |
| w2v_skipgram | prefix | nearest_centroid | 256 |
| w2v_skipgram | prefix | random_forest | 384 |

## Classifier dependence (best - worst macro-F1 across classifiers)

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.0356 | 0.0603 | 0.0990 | 0.1300 | 0.1610 | 0.1709 |  |
| ckpt_baseline / pca | 0.0212 | 0.0098 | 0.0154 | 0.0077 | 0.0129 | 0.0078 |  |
| ckpt_baseline / prefix | 0.0296 | 0.0240 | 0.0364 | 0.0352 | 0.0184 | 0.0077 |  |
| ckpt_hierarchy_mrl / prefix | 0.0233 | 0.0266 | 0.0269 | 0.0173 | 0.0126 | 0.0235 |  |
| gte_base / pca | 0.0393 | 0.0341 | 0.0358 | 0.0560 | 0.0650 | 0.0782 | 0.0874 |
| gte_base / prefix | 0.0595 | 0.0624 | 0.0807 | 0.0902 | 0.0899 | 0.0884 | 0.0928 |
| minilm / pca | 0.0426 | 0.0443 | 0.0464 | 0.0604 | 0.0699 |  |  |
| minilm / prefix | 0.0648 | 0.0629 | 0.0897 | 0.0619 | 0.0514 |  |  |
| mpnet / pca | 0.0342 | 0.0374 | 0.0333 | 0.0370 | 0.0447 | 0.0520 | 0.0415 |
| mpnet / prefix | 0.0780 | 0.0508 | 0.0359 | 0.0428 | 0.0387 | 0.0426 | 0.0488 |
| tfidf_svd / prefix | 0.0603 | 0.0758 | 0.0856 | 0.1012 | 0.1168 | 0.1280 |  |
| w2v_cbow / pca | 0.0697 | 0.0834 | 0.1018 | 0.1097 | 0.1132 | 0.1102 |  |
| w2v_cbow / prefix | 0.0606 | 0.0619 | 0.0917 | 0.0781 | 0.0826 | 0.0740 |  |
| w2v_skipgram / pca | 0.0665 | 0.0574 | 0.0724 | 0.0917 | 0.1003 | 0.1223 |  |
| w2v_skipgram / prefix | 0.0486 | 0.0410 | 0.0718 | 0.0858 | 0.1049 | 0.0929 |  |

## Retrieval precision@1 (test queries vs. train corpus)

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.2247 | 0.2466 | 0.2897 | 0.3035 | 0.3400 | 0.3473 |  |
| ckpt_baseline / pca | 0.4728 | 0.4790 | 0.4779 | 0.4794 | 0.4798 | 0.4812 |  |
| ckpt_baseline / prefix | 0.4123 | 0.4356 | 0.4396 | 0.4444 | 0.4812 | 0.4860 |  |
| ckpt_hierarchy_mrl / prefix | 0.4484 | 0.4466 | 0.4462 | 0.4498 | 0.4542 | 0.4509 |  |
| gte_base / pca | 0.5483 | 0.5834 | 0.5870 | 0.5874 | 0.5848 | 0.5830 | 0.5823 |
| gte_base / prefix | 0.3225 | 0.4688 | 0.5451 | 0.5633 | 0.5826 | 0.5794 | 0.5801 |
| minilm / pca | 0.5078 | 0.5323 | 0.5567 | 0.5764 | 0.5775 |  |  |
| minilm / prefix | 0.3732 | 0.4925 | 0.5443 | 0.5596 | 0.5742 |  |  |
| mpnet / pca | 0.5575 | 0.5761 | 0.5834 | 0.5921 | 0.5943 | 0.5958 | 0.5965 |
| mpnet / prefix | 0.4269 | 0.5243 | 0.5768 | 0.5881 | 0.5899 | 0.5958 | 0.6023 |
| tfidf_svd / prefix | 0.3670 | 0.3944 | 0.4126 | 0.4185 | 0.4327 | 0.4407 |  |
| w2v_cbow / pca | 0.3185 | 0.3331 | 0.3433 | 0.3448 | 0.3448 | 0.3448 |  |
| w2v_cbow / prefix | 0.2448 | 0.2842 | 0.3134 | 0.3243 | 0.3345 | 0.3262 |  |
| w2v_skipgram / pca | 0.4196 | 0.4495 | 0.4546 | 0.4688 | 0.4710 | 0.4728 |  |
| w2v_skipgram / prefix | 0.2995 | 0.3707 | 0.4093 | 0.4174 | 0.4272 | 0.4349 |  |

## Retrieval mrr@10 (test queries vs. train corpus)

| model | d32 | d64 | d128 | d256 | d384 | d512 | d768 |
|---|---|---|---|---|---|---|---|
| bow_svd / prefix | 0.3456 | 0.3713 | 0.4119 | 0.4365 | 0.4675 | 0.4810 |  |
| ckpt_baseline / pca | 0.5348 | 0.5384 | 0.5389 | 0.5403 | 0.5405 | 0.5408 |  |
| ckpt_baseline / prefix | 0.4888 | 0.5086 | 0.5113 | 0.5163 | 0.5409 | 0.5444 |  |
| ckpt_hierarchy_mrl / prefix | 0.5448 | 0.5455 | 0.5463 | 0.5500 | 0.5521 | 0.5514 |  |
| gte_base / pca | 0.6650 | 0.6952 | 0.6988 | 0.6988 | 0.6960 | 0.6950 | 0.6942 |
| gte_base / prefix | 0.4564 | 0.5984 | 0.6619 | 0.6793 | 0.6922 | 0.6926 | 0.6923 |
| minilm / pca | 0.6349 | 0.6570 | 0.6758 | 0.6874 | 0.6888 |  |  |
| minilm / prefix | 0.5046 | 0.6124 | 0.6573 | 0.6751 | 0.6869 |  |  |
| mpnet / pca | 0.6735 | 0.6905 | 0.6971 | 0.7031 | 0.7046 | 0.7052 | 0.7054 |
| mpnet / prefix | 0.5543 | 0.6420 | 0.6849 | 0.6974 | 0.6982 | 0.7031 | 0.7087 |
| tfidf_svd / prefix | 0.4990 | 0.5188 | 0.5335 | 0.5404 | 0.5523 | 0.5609 |  |
| w2v_cbow / pca | 0.4472 | 0.4630 | 0.4707 | 0.4734 | 0.4733 | 0.4733 |  |
| w2v_cbow / prefix | 0.3783 | 0.4201 | 0.4459 | 0.4567 | 0.4636 | 0.4613 |  |
| w2v_skipgram / pca | 0.5488 | 0.5745 | 0.5792 | 0.5889 | 0.5889 | 0.5903 |  |
| w2v_skipgram / prefix | 0.4304 | 0.5042 | 0.5372 | 0.5517 | 0.5621 | 0.5647 |  |
