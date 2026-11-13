# API coverage: Typhon stdlib vs numpy / scipy / sklearn / mne

Generated against numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, mne 1.13.2.
Method: public names via `dir()` (submodules excluded); Typhon names = union of top-level defs/classes/assignments/imports across all `.py` files under the matching `stdlib/` dir (name-level, so a name counted as implemented may be partial). Class methods listed as `.name`. Plotting/fetch/deprecated names are shown as low priority.

## Summary

| module | implemented/total | pct |
|---|---|---|
| numpy | 445/477 | 93% |
| numpy.linalg | 32/33 | 96% |
| numpy.fft | 18/19 | 94% |
| numpy.random | 61/63 | 96% |
| numpy.polynomial | 6/8 | 75% |
| numpy.ma | 214/225 | 95% |
| numpy.testing | 42/50 | 84% |
| numpy.lib.stride_tricks | 2/2 | 100% |
| numpy.strings | 42/46 | 91% |
| numpy.char | 48/65 | 73% |
| numpy.ndarray methods | 61/70 | 87% |
| numpy.random.Generator methods | 44/45 | 97% |
| scipy.cluster.hierarchy | 29/33 | 87% |
| scipy.cluster.vq | 5/6 | 83% |
| scipy.fft | 37/42 | 88% |
| scipy.integrate | 19/34 | 55% |
| scipy.interpolate | 40/58 | 68% |
| scipy.linalg | 88/99 | 88% |
| scipy.ndimage | 69/76 | 90% |
| scipy.optimize | 67/72 | 93% |
| scipy.signal | 142/159 | 89% |
| scipy.signal.windows | 26/26 | 100% |
| scipy.sparse | 42/54 | 77% |
| scipy.sparse.linalg | 35/39 | 89% |
| scipy.sparse.csgraph | 26/27 | 96% |
| scipy.spatial | 13/19 | 68% |
| scipy.spatial.distance | 27/34 | 79% |
| scipy.special | 234/359 | 65% |
| scipy.stats | 204/305 | 66% |
| scipy.stats.qmc | 6/11 | 54% |
| scipy.stats.contingency | 8/11 | 72% |
| scipy.stats continuous distributions | 77/109 | 70% |
| scipy.stats discrete distributions | 18/21 | 85% |
| scipy.stats rv_continuous methods | 22/24 | 91% |
| sklearn.calibration | 4/46 | 8% |
| sklearn.callback | 0/8 | 0% (no port) |
| sklearn.cluster | 27/27 | 100% |
| sklearn.covariance | 16/16 | 100% |
| sklearn.cross_decomposition | 4/4 | 100% |
| sklearn.datasets | 25/31 | 80% |
| sklearn.decomposition | 8/20 | 40% |
| sklearn.dummy | 3/16 | 18% |
| sklearn.ensemble | 17/19 | 89% |
| sklearn.experimental | 0/0 | 0% (no port) |
| sklearn.externals | 0/0 | 0% (no port) |
| sklearn.feature_extraction | 4/4 | 100% |
| sklearn.feature_selection | 18/19 | 94% |
| sklearn.frozen | 0/1 | 0% (no port) |
| sklearn.gaussian_process | 2/2 | 100% |
| sklearn.inspection | 2/4 | 50% |
| sklearn.isotonic | 3/16 | 18% |
| sklearn.kernel_approximation | 6/22 | 27% |
| sklearn.kernel_ridge | 1/11 | 9% |
| sklearn.linear_model | 44/44 | 100% |
| sklearn.manifold | 7/10 | 70% |
| sklearn.metrics | 77/85 | 90% |
| sklearn.mixture | 2/2 | 100% |
| sklearn.model_selection | 27/33 | 81% |
| sklearn.multiclass | 6/27 | 22% |
| sklearn.multioutput | 6/28 | 21% |
| sklearn.naive_bayes | 5/23 | 21% |
| sklearn.neighbors | 7/18 | 38% |
| sklearn.neural_network | 0/3 | 0% (no port) |
| sklearn.pipeline | 5/30 | 16% |
| sklearn.preprocessing | 29/29 | 100% |
| sklearn.random_projection | 4/21 | 19% |
| sklearn.semi_supervised | 3/3 | 100% |
| sklearn.svm | 8/8 | 100% |
| sklearn.tree | 6/8 | 75% |
| sklearn.discriminant_analysis | 2/26 | 7% |
| sklearn.impute | 3/3 | 100% |
| sklearn.compose | 3/4 | 75% |
| sklearn.utils | 19/31 | 61% |
| sklearn.utils.validation | 14/33 | 42% |
| sklearn.utils.extmath | 15/28 | 53% |
| sklearn.utils.sparsefuncs | 8/16 | 50% |
| sklearn.utils.multiclass | 5/13 | 38% |
| sklearn.utils.class_weight | 2/7 | 28% |
| sklearn.base | 17/36 | 47% |
| mne | 34/177 | 19% |
| mne.io | 9/49 | 18% |
| mne.epochs | 7/85 | 8% |
| mne.event | 9/29 | 31% |
| mne.filter | 7/20 | 35% |
| mne.time_frequency | 27/41 | 65% |
| mne.decoding | 17/28 | 60% |
| mne.preprocessing | 11/45 | 24% |
| mne.stats | 15/17 | 88% |
| mne.channels | 6/34 | 17% |
| mne.minimum_norm | 0/21 | 0% |
| mne.beamformer | 0/15 | 0% |

## Missing names per module

### numpy: 445/477
**Missing (28)**: False_, ScalarType, True_, asmatrix, bmat, bool, bytes_, complex64, float16, float32, from_dlpack, fromregex, get_include, half, long, matrix, nditer, nested_iters, object_, printoptions, recarray, record, savez, savez_compressed, sctypeDict, str_, ulong, void
*Low priority (4)*: info, show_config, show_runtime, test

### numpy.linalg: 32/33
*Low priority (1)*: test

### numpy.fft: 18/19
*Low priority (1)*: test

### numpy.random: 61/63
**Missing (1)**: set_bit_generator
*Low priority (1)*: test

### numpy.polynomial: 6/8
**Missing (1)**: set_default_printstyle
*Low priority (1)*: test

### numpy.ma: 214/225
**Missing (6)**: append, flatten_structured_array, fromflex, masked_print_option, mr_, mvoid
*Low priority (5)*: alltrue, in1d, round_, sometrue, test

### numpy.testing: 42/50
**Missing (7)**: NUMPY_ROOT, TestCase, check_support_sve, rundocs, runstring, tempdir, temppath
*Low priority (1)*: test

### numpy.lib.stride_tricks: 2/2
Complete.

### numpy.strings: 42/46
**Missing (4)**: decode, encode, mod, translate

### numpy.char: 48/65
**Missing (17)**: array_function_dispatch, asnarray, bytes_, character, chararray, decode, encode, mod, narray, ndarray, set_module, slice, str_, strings_multiply, strings_partition, strings_rpartition, translate

### numpy.ndarray methods: 61/70
**Missing (9)**: .base, .ctypes, .device, .dump, .dumps, .getfield, .setfield, .setflags, .to_device

### numpy.random.Generator methods: 44/45
**Missing (1)**: .bit_generator

### scipy.cluster.hierarchy: 29/33
**Missing (4)**: ClusterWarning, DisjointSet, from_mlab_linkage, to_mlab_linkage

### scipy.cluster.vq: 5/6
**Missing (1)**: py_vq

### scipy.fft: 37/42
**Missing (4)**: register_backend, set_backend, set_global_backend, skip_backend
*Low priority (1)*: test

### scipy.integrate: 19/34
**Missing (14)**: BDF, DOP853, DenseOutput, LSODA, OdeSolver, RK23, RK45, Radau, complex_ode, cubature, lebedev_rule, nsum, qmc_quad, tanhsinh
*Low priority (1)*: test

### scipy.interpolate: 40/58
**Missing (17)**: AAA, BPoly, BivariateSpline, FloaterHormannInterpolator, LSQBivariateSpline, LSQSphereBivariateSpline, NdBSpline, NdPPoly, Rbf, RectBivariateSpline, RectSphereBivariateSpline, SmoothBivariateSpline, SmoothSphereBivariateSpline, bisplev, bisplrep, interp2d, pchip
*Low priority (1)*: test

### scipy.linalg: 88/99
**Missing (10)**: cdf2rdf, clarkson_woodruff_transform, cossin, find_best_blas_type, get_blas_funcs, get_lapack_funcs, qr_delete, qr_insert, qr_multiply, qr_update
*Low priority (1)*: test

### scipy.ndimage: 69/76
**Missing (6)**: fourier_ellipsoid, generic_gradient_magnitude, generic_laplace, value_indices, vectorized_filter, watershed_ift
*Low priority (1)*: test

### scipy.optimize: 67/72
**Missing (4)**: InverseJacobian, LbfgsInvHessProduct, linprog_verbose_callback, quadratic_assignment
*Low priority (1)*: test

### scipy.signal: 142/159
**Missing (16)**: BadCoefficients, ShortTimeFFT, StateSpace, TransferFunction, ZerosPolesGain, band_stop_obj, closest_STFT_dual_window, convolve2d, correlate2d, envelope, find_peaks_cwt, firwin_2d, gammatone, max_len_seq, place_poles, whittaker_henderson
*Low priority (1)*: test

### scipy.signal.windows: 26/26
Complete.

### scipy.sparse: 42/54
**Missing (12)**: SparseEfficiencyWarning, SparseWarning, expand_dims, get_index_dtype, load_npz, matrix_transpose, permute_dims, safely_cast_index_arrays, save_npz, sparray, spmatrix, swapaxes

### scipy.sparse.linalg: 35/39
**Missing (3)**: LaplacianNd, funm_multiply_krylov, use_solver
*Low priority (1)*: test

### scipy.sparse.csgraph: 26/27
*Low priority (1)*: test

### scipy.spatial: 13/19
**Missing (2)**: Rectangle, SphericalVoronoi
*Low priority (4)*: convex_hull_plot_2d, delaunay_plot_2d, test, voronoi_plot_2d

### scipy.spatial.distance: 27/34
**Missing (7)**: CDistMetricWrapper, Callable, MetricInfo, PDistMetricWrapper, norm, partial, rel_entr

### scipy.special: 234/359
**Missing (124)**: SpecialFunctionError, SpecialFunctionWarning, ai_zeros, airye, assoc_laguerre, bernoulli, besselpoly, bi_zeros, c_roots, cg_roots, chebyc, chebys, chebyt, chebyu, chndtridf, chndtrinc, diric, ellip_harm, ellip_harm_2, ellip_normal, erf_zeros, errstate, euler, exprel, factorial2, factorialk, fresnel_zeros, fresnelc_zeros, fresnels_zeros, gegenbauer, genlaguerre, geterr, h1vp, h2vp, h_roots, hankel1, hankel1e, hankel2, hankel2e, he_roots, hermite, hermitenorm, it2i0k0, it2j0y0, it2struve0, itairy, iti0k0, itj0y0, itmodstruve0, itstruve0, ivp, j_roots, jacobi, jnjnp_zeros, js_roots, jvp, kvp, l_roots, la_roots, laguerre, legendre, lmbda, log_wright_bessel, lqmn, lqn, mathieu_a, mathieu_b, mathieu_cem, mathieu_even_coef, mathieu_modcem1, mathieu_modcem2, mathieu_modsem1, mathieu_modsem2, mathieu_odd_coef, mathieu_sem, modfresnelm, modfresnelp, ncfdtridfd, ncfdtridfn, ncfdtrinc, nctdtridf, nctdtrinc, nrdtrimn, nrdtrisd, obl_ang1, obl_ang1_cv, obl_cv, obl_cv_seq, obl_rad1, obl_rad1_cv, obl_rad2, obl_rad2_cv, pbdn_seq, pbdv_seq, pbvv_seq, powm1, pro_ang1, pro_ang1_cv, pro_cv, pro_cv_seq, pro_rad1, pro_rad1_cv, pro_rad2, pro_rad2_cv, ps_roots, riccati_jn, riccati_yn, s_roots, seterr, sh_chebyt, sh_chebyu, sh_jacobi, sh_legendre, sinc, stirling2, t_roots, ts_roots, u_roots, us_roots, wright_bessel, y0_zeros, y1_zeros, y1p_zeros, yvp
*Low priority (1)*: test

### scipy.stats: 204/305
**Missing (96)**: Binomial, BootstrapMethod, CensoredData, ConstantInputWarning, Covariance, DegenerateDataWarning, FitError, Logistic, Mixture, MonteCarloMethod, NearConstantInputWarning, Normal, PermutationMethod, Uniform, abs, argus, barnard_exact, bayes_mvs, bootstrap, boschloo_exact, bws_test, chatterjeexi, crystalball, directional_stats, dirichlet_multinomial, dpareto_lognorm, dunnett, ecdf, estimated_cdf, exp, expectile, exponpow, gausshyper, genexpon, gengamma, genhalflogistic, genhyperbolic, geninvgauss, goodness_of_fit, gstd, gzscore, halfgennorm, halflogistic, invweibull, irwinhall, jf_skew_t, kappa4, ksone, kstat, kstatvar, kstwo, kstwobign, landau, laplace_asymmetric, levy_stable, lmoment, log, logrank, make_distribution, matrix_t, monte_carlo_test, multiscale_graphcorr, multivariate_hypergeom, mvsdist, nchypergeom_fisher, nchypergeom_wallenius, normal_inverse_gamma, norminvgauss, obrientransform, order_statistic, permutation_test, poisson_binom, power, powerlognorm, powernorm, ppcc_max, quantile, quantile_test, random_table, rel_breitwigner, sigmaclip, skewcauchy, sobol_indices, spearmanrho, studentized_range, trapezoid, truncate, truncpareto, truncweibull_min, tukey_hsd, tukeylambda, uniform_direction, unitary_group, vonmises_fisher, vonmises_line, wasserstein_distance_nd
*Low priority (5)*: boxcox_normplot, ppcc_plot, probplot, test, yeojohnson_normplot

### scipy.stats.qmc: 6/11
**Missing (5)**: MultinomialQMC, MultivariateNormalQMC, PoissonDisk, QMCEngine, geometric_discrepancy

### scipy.stats.contingency: 8/11
**Missing (3)**: power_divergence, reduce, xp_capabilities

### scipy.stats continuous distributions: 77/109
**Missing (32)**: ksone, kstwo, kstwobign, dpareto_lognorm, exponpow, truncweibull_min, genexpon, gengamma, genhalflogistic, genhyperbolic, halflogistic, gausshyper, geninvgauss, norminvgauss, invweibull, jf_skew_t, landau, laplace_asymmetric, kappa4, powerlognorm, powernorm, irwinhall, skewcauchy, trapezoid, truncpareto, tukeylambda, vonmises_line, halfgennorm, crystalball, argus, studentized_range, rel_breitwigner

### scipy.stats discrete distributions: 18/21
**Missing (3)**: poisson_binom, nchypergeom_fisher, nchypergeom_wallenius

### scipy.stats rv_continuous methods: 22/24
**Missing (2)**: .fit_loc_scale, .random_state

### sklearn.calibration: 4/46
**Missing (42)**: BaseEstimator, CalibrationDisplay, ClassifierMixin, FrozenEstimator, HalfBinomialLoss, HalfMultinomialLoss, HalfMultinomialLossArrayAPI, HasMethods, Integral, Interval, LabelEncoder, LeaveOneOut, LinearSVC, MetaEstimatorMixin, MetadataRouter, MethodMapping, Parallel, Real, RegressorMixin, StrOptions, check_array, check_classification_targets, check_consistent_length, check_cv, check_is_fitted, column_or_1d, cross_val_predict, delayed, expit, get_namespace, get_namespace_and_device, get_tags, indexable, label_binarize, log, minimize, minimize_scalar, move_to, process_routing, signature, softmax, validate_params

### sklearn.callback: 0/8 (no port at all)
**Missing (8)**: AutoPropagatedCallback, CallbackContext, CallbackSupportMixin, FitCallback, ProgressBar, ScoringMonitor, ScoringMonitorLog, with_callbacks

### sklearn.cluster: 27/27
Complete.

### sklearn.covariance: 16/16
Complete.

### sklearn.cross_decomposition: 4/4
Complete.

### sklearn.datasets: 25/31
**Missing (6)**: load_files, load_linnerud, load_sample_image, load_sample_images, load_svmlight_file, load_svmlight_files

### sklearn.decomposition: 8/20
**Missing (12)**: DictionaryLearning, LatentDirichletAllocation, MiniBatchDictionaryLearning, MiniBatchNMF, MiniBatchSparsePCA, SparseCoder, SparsePCA, dict_learning, dict_learning_online, fastica, non_negative_factorization, sparse_encode

### sklearn.dummy: 3/16
**Missing (13)**: BaseEstimator, ClassifierMixin, Integral, Interval, MultiOutputMixin, Real, RegressorMixin, StrOptions, check_array, check_consistent_length, check_is_fitted, class_distribution, validate_data

### sklearn.ensemble: 17/19
**Missing (2)**: BaseEnsemble, RandomTreesEmbedding

### sklearn.experimental: 0/0 (no port at all)
Complete.

### sklearn.externals: 0/0 (no port at all)
Complete.

### sklearn.feature_extraction: 4/4
Complete.

### sklearn.feature_selection: 18/19
**Missing (1)**: SelectorMixin

### sklearn.frozen: 0/1 (no port at all)
**Missing (1)**: FrozenEstimator

### sklearn.gaussian_process: 2/2
Complete.

### sklearn.inspection: 2/4
**Missing (2)**: DecisionBoundaryDisplay, PartialDependenceDisplay

### sklearn.isotonic: 3/16
**Missing (13)**: BaseEstimator, Interval, Real, RegressorMixin, StrOptions, TransformerMixin, check_array, check_consistent_length, check_is_fitted, parse_version, sp_base_version, spearmanr, validate_params

### sklearn.kernel_approximation: 6/22
**Missing (16)**: BaseEstimator, ClassNamePrefixFeaturesOutMixin, Integral, Interval, KERNEL_PARAMS, PAIRWISE_KERNEL_FUNCTIONS, Real, StrOptions, TransformerMixin, check_is_fitted, fft, get_namespace_and_device, ifft, pairwise_kernels, safe_sparse_dot, validate_data

### sklearn.kernel_ridge: 1/11
**Missing (10)**: BaseEstimator, Interval, MultiOutputMixin, PAIRWISE_KERNEL_FUNCTIONS, Real, RegressorMixin, StrOptions, check_is_fitted, pairwise_kernels, validate_data

### sklearn.linear_model: 44/44
Complete.

### sklearn.manifold: 7/10
**Missing (3)**: locally_linear_embedding, smacof, spectral_embedding

### sklearn.metrics: 77/85
**Missing (8)**: ConfusionMatrixDisplay, DetCurveDisplay, DistanceMetric, PrecisionRecallDisplay, PredictionErrorDisplay, RocCurveDisplay, consensus_score, metric_at_thresholds

### sklearn.mixture: 2/2
Complete.

### sklearn.model_selection: 27/33
**Missing (6)**: BaseCrossValidator, BaseShuffleSplit, FixedThresholdClassifier, LearningCurveDisplay, TunedThresholdClassifierCV, ValidationCurveDisplay

### sklearn.multiclass: 6/27
**Missing (21)**: BaseEstimator, ClassifierMixin, HasMethods, Integral, Interval, LabelBinarizer, MetaEstimatorMixin, MetadataRouter, MethodMapping, MultiOutputMixin, Parallel, Real, available_if, check_classification_targets, check_is_fitted, delayed, get_tags, is_classifier, pairwise_distances_argmin, process_routing, validate_data

### sklearn.multioutput: 6/28
**Missing (22)**: ABCMeta, BaseEstimator, ClassifierMixin, HasMethods, Integral, MetaEstimatorMixin, MetadataRouter, MethodMapping, Parallel, RegressorMixin, StrOptions, abstractmethod, available_if, check_classification_targets, check_is_fitted, cross_val_predict, delayed, get_tags, has_fit_parameter, is_classifier, process_routing, validate_data

### sklearn.naive_bayes: 5/23
**Missing (18)**: ABCMeta, BaseEstimator, ClassifierMixin, Integral, Interval, LabelBinarizer, Real, abstractmethod, binarize, check_is_fitted, check_non_negative, get_namespace, get_namespace_and_device, label_binarize, move_to, safe_sparse_dot, size, validate_data

### sklearn.neighbors: 7/18
**Missing (11)**: BallTree, KDTree, KNeighborsTransformer, LocalOutlierFactor, NeighborhoodComponentsAnalysis, RadiusNeighborsTransformer, VALID_METRICS, VALID_METRICS_SPARSE, kneighbors_graph, radius_neighbors_graph, sort_graph_by_row_values

### sklearn.neural_network: 0/3 (no port at all)
**Missing (3)**: BernoulliRBM, MLPClassifier, MLPRegressor

### sklearn.pipeline: 5/30
**Missing (25)**: Bunch, CallbackSupportMixin, Counter, FunctionTransformer, HasMethods, Hidden, MetadataRouter, MethodMapping, NotFittedError, Parallel, TransformerMixin, available_if, chain, check_is_fitted, check_memory, copy, deepcopy, defaultdict, delayed, get_namespace, get_namespace_and_device, get_routing_for_object, get_tags, islice, process_routing

### sklearn.preprocessing: 29/29
Complete.

### sklearn.random_projection: 4/21
**Missing (17)**: ABCMeta, BaseEstimator, BaseRandomProjection, ClassNamePrefixFeaturesOutMixin, DataDimensionalityWarning, Integral, Interval, Real, StrOptions, TransformerMixin, abstractmethod, check_array, check_is_fitted, safe_sparse_dot, sample_without_replacement, validate_data, validate_params

### sklearn.semi_supervised: 3/3
Complete.

### sklearn.svm: 8/8
Complete.

### sklearn.tree: 6/8
*Low priority (2)*: export_graphviz, plot_tree

### sklearn.discriminant_analysis: 2/26
**Missing (24)**: BaseEstimator, ClassNamePrefixFeaturesOutMixin, ClassifierMixin, DiscriminantAnalysisPredictionMixin, HasMethods, Integral, Interval, LinearClassifierMixin, Real, StandardScaler, StrOptions, TransformerMixin, check_classification_targets, check_is_fitted, check_same_namespace, device, empirical_covariance, get_namespace, ledoit_wolf, shrunk_covariance, size, softmax, unique_labels, validate_data

### sklearn.impute: 3/3
Complete.

### sklearn.compose: 3/4
**Missing (1)**: make_column_selector

### sklearn.utils: 19/31
**Missing (11)**: ClassifierTags, DataConversionWarning, InputTags, RegressorTags, Tags, TargetTags, TransformerTags, all_estimators, estimator_html_repr, get_tags, safe_mask
*Low priority (1)*: deprecated

### sklearn.utils.validation: 14/33
**Missing (19)**: ComplexWarning, DataConversionWarning, FLOAT_DTYPES, FiniteStatus, Parameter, PositiveSpectrumWarning, Sequence, check_memory, cy_isfinite, get_namespace, get_namespace_and_device, get_tags, is_pandas_df_or_series, isclass, move_to, reduce, signature, validate_data, wraps

### sklearn.utils.extmath: 15/28
**Missing (12)**: Integral, Interval, StrOptions, check_array, csr_row_norms, device, get_namespace, get_namespace_and_device, nullcontext, partial, sparse_matmul_to_dense, validate_params
*Low priority (1)*: deprecated

### sklearn.utils.sparsefuncs: 8/16
**Missing (8)**: LinearOperator, csr_matmul_csr_to_dense, incr_mean_variance_axis, inplace_swap_column, inplace_swap_row, inplace_swap_row_csc, inplace_swap_row_csr, sparse_matmul_to_dense

### sklearn.utils.multiclass: 5/13
**Missing (7)**: Sequence, attach_unique, cached_unique, chain, check_array, get_namespace, issparse
*Low priority (1)*: VisibleDeprecationWarning

### sklearn.utils.class_weight: 2/7
**Missing (5)**: StrOptions, get_namespace_and_device, move_to, size, validate_params

### sklearn.base: 17/36
**Missing (19)**: AttrsDict, ClassifierTags, InconsistentVersionWarning, ParamsDict, RegressorTags, ReprHTMLMixin, Tags, TargetTags, TransformerTags, check_array, check_is_fitted, config_context, defaultdict, estimator_html_repr, get_config, get_tags, is_pandas_na, is_scalar_nan, validate_parameter_constraints

### mne: 34/177
**Missing (143)**: AcqParserFIF, BaseEpochs, BiHemiLabel, Covariance, Dipole, DipoleFixed, Forward, HEDAnnotations, Label, MixedSourceEstimate, MixedVectorSourceEstimate, Report, SourceEstimate, SourceMorph, SourceSpaces, Transform, VectorSourceEstimate, VolSourceEstimate, VolVectorSourceEstimate, add_reference_channels, add_source_space_distances, annotations_from_events, apply_forward, apply_forward_raw, average_forward_solutions, compute_covariance, compute_rank, compute_raw_covariance, compute_source_morph, concatenate_epochs, convert_forward_solution, count_annotations, count_events, create_default_subject, decimate_surface, dig_mri_distances, extract_label_time_course, find_layout, fit_dipole, get_config, get_config_path, get_head_surf, get_meg_helmet_surf, get_montage_volume_labels, get_volume_labels_from_aseg, get_volume_labels_from_src, grade_to_tris, grade_to_vertices, grand_average, grow_labels, head_to_mni, head_to_mri, label_adjacency, label_sign_flip, labels_to_stc, make_ad_hoc_cov, make_bem_model, make_bem_solution, make_field_map, make_fixed_length_epochs, make_forward_dipole, make_forward_solution, make_sphere_model, match_channel_orders, morph_labels, morph_source_spaces, open_docs, open_report, parse_config, pick_channels_cov, pick_channels_forward, pick_types_forward, random_parcellation, read_annotations, read_bem_solution, read_bem_surfaces, read_cov, read_dipole, read_epochs_eeglab, read_epochs_fieldtrip, read_epochs_kit, read_evoked_besa, read_evoked_fieldtrip, read_evokeds_mff, read_forward_solution, read_freesurfer_lut, read_label, read_labels_from_annot, read_lta, read_morph_map, read_proj, read_reject_parameters, read_source_estimate, read_source_morph, read_source_spaces, read_surface, read_talxfm, read_trans, read_tri, read_vectorview_selection, rename_channels, scale_bem, scale_labels, scale_mri, scale_source_space, sensitivity_map, set_bipolar_reference, set_cache_dir, set_eeg_reference, set_log_file, set_memmap_min_size, setup_source_space, setup_volume_source_space, spatial_dist_adjacency, spatial_inter_hemi_adjacency, spatial_src_adjacency, spatial_tris_adjacency, spatio_temporal_dist_adjacency, spatio_temporal_src_adjacency, spatio_temporal_tris_adjacency, split_label, stc_near_sensors, stc_to_label, sys_info, transform_surface_to, use_coil_def, use_log_level, verbose, vertex_to_mni, volume_label_adjacency, what, whiten_evoked, write_bem_solution, write_bem_surfaces, write_cov, write_forward_solution, write_head_bem, write_label, write_labels_to_annot, write_proj, write_source_spaces, write_surface, write_trans

### mne.io: 9/49
**Missing (39)**: BaseRaw, Raw, anonymize_info, get_channel_type_constants, match_channel_orders, read_epochs_eeglab, read_epochs_fieldtrip, read_epochs_kit, read_evoked_besa, read_evoked_fieldtrip, read_evokeds_mff, read_fiducials, read_raw, read_raw_ant, read_raw_artemis123, read_raw_boxy, read_raw_bti, read_raw_cnt, read_raw_ctf, read_raw_curry, read_raw_egi, read_raw_eximia, read_raw_eyelink, read_raw_fieldtrip, read_raw_fil, read_raw_gdf, read_raw_hitachi, read_raw_kit, read_raw_mef, read_raw_nedf, read_raw_neuralynx, read_raw_nicolet, read_raw_nihon, read_raw_nirx, read_raw_nsx, read_raw_persyst, read_raw_snirf, write_fiducials, write_info
*Low priority (1)*: show_fiff

### mne.epochs: 7/85
**Missing (78)**: Annotations, BaseEpochs, Callable, Color, ConductorModel, ContainsMixin, Counter, EpochAnnotationsMixin, EpochsFIF, EpochsSpectrum, ExtendedTimeMixin, FIFF, FileLike, FilterMixin, GetEpochsMixin, INT32_MAX, InterpolationMixin, Iterable, Iterator, Literal, Path, ProjMixin, RandomState, ReferenceMixin, Self, SetChannelsMixin, SizeMixin, SpectrumMixin, TYPE_CHECKING, UpdateChannelsMixin, average_movements, bootstrap, channel_indices_by_type, channel_type, check_fname, check_random_state, combine_event_ids, concatenate_epochs, copy_function_doc_to_method_doc, deepcopy, detrend, dir_tree_find, end_block, equalize_epoch_counts, events_from_annotations, fiff_open, fill_doc, getfullargspec, legacy, logger, make_fixed_length_epochs, make_fixed_length_events, make_metadata, match_event_names, object_size, parallel_func, partial, pick_channels, pick_info, read_tag, repr_html, rescale, rng_uniform, setup_proj, sizeof_fmt, start_and_end_file, start_block, verbose, warn, write_complex_double_matrix, write_complex_float_matrix, write_double_matrix, write_float, write_float_matrix, write_id, write_int, write_meas_info, write_string

### mne.event: 9/29
**Missing (20)**: AcqParserFIF, FIFF, Path, Sequence, check_fname, count_events, define_target_events, dir_tree_find, end_block, fiff_open, fill_doc, logger, match_event_names, pick_channels, read_tag, start_and_end_file, start_block, verbose, warn, write_int

### mne.filter: 7/20
**Missing (13)**: Counter, FilterMixin, deepcopy, design_mne_c_filter, detrend, gcd, logger, lru_cache, parallel_func, partial, sum_squared, verbose, warn

### mne.time_frequency: 27/41
**Missing (14)**: BaseTFR, EpochsSpectrumArray, RawTFR, RawTFRArray, SpectrumArray, combine_spectrum, combine_tfr, csd_tfr, fit_iir_model_raw, pick_channels_csd, read_csd, read_spectrum, read_tfrs, write_tfrs

### mne.decoding: 17/28
**Missing (11)**: BaseEstimator, SSD, SpatialFilter, TimeFrequency, TransformerMixin, XdawnTransformer, get_spatial_filter_from_estimator, read_csp, read_spoc, read_ssd, read_xdawn_transformer

### mne.preprocessing: 11/45
**Missing (34)**: GradientRemover, annotate_amplitude, annotate_break, annotate_movement, annotate_nan, apply_pca_obs, compute_average_dev_head_t, compute_bridged_electrodes, compute_current_source_density, compute_fine_calibration, compute_maxwell_basis, compute_proj_ecg, compute_proj_eog, compute_proj_hfc, corrmap, cortical_signal_suppression, equalize_bads, find_bad_channels_lof, find_bad_channels_maxwell, fix_stim_artifact, get_score_funcs, ica_find_ecg_events, ica_find_eog_events, interpolate_bridged_electrodes, maxwell_filter, maxwell_filter_prepare_emptyroom, oversampled_temporal_projection, read_eog_regression, read_fine_calibration, read_ica, read_ica_eeglab, realign_raw, remove_fmri_gradient_artifact, write_fine_calibration

### mne.stats: 15/17
**Missing (2)**: linear_regression_raw, summarize_clusters_stc

### mne.channels: 6/34
**Missing (28)**: Layout, combine_channels, compute_dev_head_t, compute_native_head_t, find_layout, fix_mag_coil_types, generate_2d_layout, get_builtin_ch_adjacencies, get_builtin_montages, make_1020_channel_selections, make_eeg_layout, make_grid_layout, read_custom_montage, read_dig_captrak, read_dig_curry, read_dig_dat, read_dig_egi, read_dig_fif, read_dig_hpts, read_dig_localite, read_dig_polhemus_isotrak, read_layout, read_meg_canonical_info, read_polhemus_fastscan, read_vectorview_selection, rename_channels, transform_to_head, unify_bad_channels

### mne.minimum_norm: 0/21
**Missing (21)**: INVERSE_METHODS, InverseOperator, apply_inverse, apply_inverse_cov, apply_inverse_epochs, apply_inverse_raw, apply_inverse_tfr_epochs, compute_rank_inverse, compute_source_psd, compute_source_psd_epochs, estimate_snr, get_cross_talk, get_point_spread, make_inverse_operator, make_inverse_resolution_matrix, prepare_inverse_operator, read_inverse_operator, resolution_metrics, source_band_induced_power, source_induced_power, write_inverse_operator

### mne.beamformer: 0/15
**Missing (15)**: Beamformer, apply_dics, apply_dics_csd, apply_dics_epochs, apply_dics_tfr_epochs, apply_lcmv, apply_lcmv_cov, apply_lcmv_epochs, apply_lcmv_raw, make_dics, make_lcmv, make_lcmv_resolution_matrix, rap_music, read_beamformer, trap_music
