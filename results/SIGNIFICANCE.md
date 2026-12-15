# Statistical comparison of embedders

Friedman test on `test_macro_f1` over 90 blocks (width x classifier x seed), 15 models: chi2 = 1074.49, p = 1.61e-220.

Nemenyi critical difference at alpha 0.05: 2.261 rank units. Models whose mean ranks differ by less than this are not significantly different.

| model | mean rank |
|---|---|
| gte_base / pca | 1.33 |
| mpnet / pca | 1.94 |
| minilm / pca | 3.79 |
| mpnet / prefix | 4.12 |
| minilm / prefix | 6.16 |
| gte_base / prefix | 6.28 |
| w2v_skipgram / pca | 6.90 |
| ckpt_baseline / pca | 8.54 |
| tfidf_svd / prefix | 8.81 |
| ckpt_hierarchy_mrl / prefix | 9.57 |
| w2v_skipgram / prefix | 10.47 |
| ckpt_baseline / prefix | 10.89 |
| w2v_cbow / pca | 12.98 |
| bow_svd / prefix | 14.07 |
| w2v_cbow / prefix | 14.16 |

Not significantly different (model pairs):

- gte_base / pca vs mpnet / pca
- mpnet / pca vs minilm / pca
- mpnet / pca vs mpnet / prefix
- minilm / pca vs mpnet / prefix
- mpnet / prefix vs minilm / prefix
- mpnet / prefix vs gte_base / prefix
- minilm / prefix vs gte_base / prefix
- minilm / prefix vs w2v_skipgram / pca
- gte_base / prefix vs w2v_skipgram / pca
- w2v_skipgram / pca vs ckpt_baseline / pca
- w2v_skipgram / pca vs tfidf_svd / prefix
- ckpt_baseline / pca vs tfidf_svd / prefix
- ckpt_baseline / pca vs ckpt_hierarchy_mrl / prefix
- ckpt_baseline / pca vs w2v_skipgram / prefix
- tfidf_svd / prefix vs ckpt_hierarchy_mrl / prefix
- tfidf_svd / prefix vs w2v_skipgram / prefix
- tfidf_svd / prefix vs ckpt_baseline / prefix
- ckpt_hierarchy_mrl / prefix vs w2v_skipgram / prefix
- ckpt_hierarchy_mrl / prefix vs ckpt_baseline / prefix
- w2v_skipgram / prefix vs ckpt_baseline / prefix
- ckpt_baseline / prefix vs w2v_cbow / pca
- w2v_cbow / pca vs bow_svd / prefix
- w2v_cbow / pca vs w2v_cbow / prefix
- bow_svd / prefix vs w2v_cbow / prefix

# Statistical comparison of classifiers

Friedman test on `test_macro_f1` over 92 blocks (embedder x reduction x width, seeds averaged), 6 classifiers: chi2 = 256.91, p = 1.81e-53.

Nemenyi critical difference at alpha 0.05: 0.786 rank units. Classifiers whose mean ranks differ by less than this are not significantly different.

| classifier | mean rank |
|---|---|
| logreg | 1.77 |
| mlp | 2.15 |
| hier_topdown_logreg | 2.90 |
| knn | 4.59 |
| nearest_centroid | 4.59 |
| random_forest | 5.00 |

Not significantly different (classifier pairs):

- logreg vs mlp
- mlp vs hier_topdown_logreg
- knn vs nearest_centroid
- knn vs random_forest
- nearest_centroid vs random_forest
