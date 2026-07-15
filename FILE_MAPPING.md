# File Mapping — Old Path → New Path

This file exists purely as a paper trail for the reorganization done in July 2026.
**No code inside any `.py` file was rewritten, refactored, or altered** — every
file below was only *copied* to a new folder and, in most cases, *renamed* to
something easy to understand right away. If you ever need to diff a script against its
original version, this table tells you where it came from.

| Old path (in `collected1/`) | New path (in `AICD_MultiFF_Analysis/`) |
|---|---|
| `01_hotspot_landscape.py` | `02_contact_and_network_analysis/residue_hotspot_landscape.py` |
| `01_rg_ree_flory.py` | `01_structural_ensemble/rg_ree_overlay_and_flory_scaling.py` |
| `01_saxs_analysis.py` | `08_saxs_analysis/saxs_guinier_kratky_porod_pr_analysis.py` |
| `02_CN.py` | `02_contact_and_network_analysis/circular_diagram_and_centrality_network_v2.py` |
| `02_circular_and_network_analysis.py` | `02_contact_and_network_analysis/circular_diagram_and_centrality_network.py` |
| `02_contact_maps.py` | `02_contact_and_network_analysis/ca_contact_maps_and_difference_maps.py` |
| `02_rg_ree_sasa_analysis.py` | `01_structural_ensemble/rg_ree_sasa_ensemble_statistics.py` |
| `03_pca_free_energy.py` | `04_pca_free_energy_landscape/pca_free_energy_landscape_single_FF.py` |
| `03_secondary_structure.py` | `03_secondary_structure/per_residue_ss_propensity_all_FF.py` |
| `04_pca_shared_space.py` | `04_pca_free_energy_landscape/pca_shared_conformational_space_all_FF.py` |
| `04_secondary_structure.py` | `03_secondary_structure/ss_content_timeseries_and_convergence.py` |
| `05_convergence_analysis.py` | `07_convergence_diagnostics/replica_convergence_charmm36m.py` |
| `05_saxs_md_validation.py` | `08_saxs_analysis/saxs_md_rg_validation_and_dimensionality_reduction.py` |
| `06_hbond_analysis.py` | `06_hbond_analysis/hbond_count_and_distribution.py` |
| `06_publication_figures.py` | `09_publication_figures_and_summary/publication_multipanel_figures.py` |
| `07_yenpty_motif.py` | `05_dynamics_and_motif_analysis/yenpty_motif_solvent_exposure.py` |
| `08_dccm.py` | `05_dynamics_and_motif_analysis/dynamic_cross_correlation_matrix.py` |
| `09_summary_figure.py` | `09_publication_figures_and_summary/master_summary_table_and_radar_chart.py` |
| `10_interaction_network.py` | `02_contact_and_network_analysis/saltbridge_hbond_hydrophobic_network.py` |
| `12_advanced_network_analysis.py` | `02_contact_and_network_analysis/advanced_interaction_network_figures.py` |
| `13_betweenness_centrality_network.py` | `02_contact_and_network_analysis/betweenness_centrality_hub_network.py` |
| `14_secondary_structure_normalization.py` | `03_secondary_structure/ss_normalization_relative_to_reference_FF.py` |
| `3_ff/comparision_plot.py` | `10_force_field_comparison/rg_ree_kde_distribution_comparison.py` |
| `3_ff/histogram_comparision_plot.py` | `10_force_field_comparison/rg_ree_histogram_comparison.py` |
| `3_ff/secondary_structures_comparision.py` | `10_force_field_comparison/secondary_structure_comparison.py` |
| `Amber99-DISP/Rg_Ree_distribution.py` | `11_per_forcefield_local_scripts/Amber99-DISP/rg_ree_distribution_histograms.py` |
| `Amber99-DISP/conformational_claude.py` | `11_per_forcefield_local_scripts/Amber99-DISP/conformational_ensemble_stacked_v2.py` |
| `Amber99-DISP/plot_conformational_ensemble.py` | `11_per_forcefield_local_scripts/Amber99-DISP/conformational_ensemble_stacked_v1.py` |
| `Amber99-DISP/plot_dssp_ensemble.py` | `11_per_forcefield_local_scripts/Amber99-DISP/dssp_ensemble_heatmap.py` |
| `Amber99-DISP/plot_secondary_structure.py` | `11_per_forcefield_local_scripts/Amber99-DISP/secondary_structure_vs_rg_binned.py` |
| `Amber99-DISP/python make_ss_fraction.py` | `11_per_forcefield_local_scripts/Amber99-DISP/make_ss_fraction.py` |
| `Amber99SB-ILDN/Rg_Ree_distribution.py` | `11_per_forcefield_local_scripts/Amber99SB-ILDN/rg_ree_distribution_histograms.py` |
| `Amber99SB-ILDN/plot_conformational_ensemble.py` | `11_per_forcefield_local_scripts/Amber99SB-ILDN/conformational_ensemble_stacked.py` |
| `Amber99SB-ILDN/plot_dssp_ensemble.py` | `11_per_forcefield_local_scripts/Amber99SB-ILDN/dssp_ensemble_heatmap.py` |
| `Amber99SB-ILDN/python make_ss_fraction.py` | `11_per_forcefield_local_scripts/Amber99SB-ILDN/make_ss_fraction.py` |
| `Charmm36/Rg_Ree_distribution.py` | `11_per_forcefield_local_scripts/Charmm36/rg_ree_distribution_histograms.py` |
| `Charmm36/plot_conformational_ensemble.py` | `11_per_forcefield_local_scripts/Charmm36/conformational_ensemble_stacked.py` |
| `Charmm36/plot_dssp_ensemble.py` | `11_per_forcefield_local_scripts/Charmm36/dssp_ensemble_heatmap.py` |
| `Charmm36/plot_secondary_structure.py` | `11_per_forcefield_local_scripts/Charmm36/secondary_structure_vs_rg_binned.py` |
| `Charmm36/python make_ss_fraction.py` | `11_per_forcefield_local_scripts/Charmm36/make_ss_fraction.py` |
| `SAXS_Analysis/SAXS_DISP/disp_saxs.py` | `08_saxs_analysis/per_forcefield_saxs_processing/SAXS_DISP_variant/pr_distribution_from_gnom_output.py` |
| `SAXS_Analysis/amber99sb_disp/ildn_saxs.py` | `08_saxs_analysis/per_forcefield_saxs_processing/amber99sb_disp/pr_distribution_from_gnom_output.py` |
| `SAXS_Analysis/amber99sb_ildn/crysol_outputs/CoE/Central.py` | `08_saxs_analysis/crysol_frame_sorting_toolkit_CoE/Central.py` |
| `SAXS_Analysis/amber99sb_ildn/crysol_outputs/CoE/Parameters.py` | `08_saxs_analysis/crysol_frame_sorting_toolkit_CoE/Parameters.py` |
| `SAXS_Analysis/amber99sb_ildn/crysol_outputs/CoE/Scripts/Rg_frame_sort.py` | `08_saxs_analysis/crysol_frame_sorting_toolkit_CoE/Scripts/Rg_frame_sort.py` |
| `SAXS_Analysis/amber99sb_ildn/crysol_outputs/CoE/Scripts/SAXS_spec_gen.py` | `08_saxs_analysis/crysol_frame_sorting_toolkit_CoE/Scripts/SAXS_spec_gen.py` |
| `SAXS_Analysis/amber99sb_ildn/crysol_outputs/CoE/Scripts/Sec_frame_sort.py` | `08_saxs_analysis/crysol_frame_sorting_toolkit_CoE/Scripts/Sec_frame_sort.py` |
| `SAXS_Analysis/charmm36m/advanced_rg_saxs.py` | `08_saxs_analysis/per_forcefield_saxs_processing/charmm36m/rg_saxs_intensity_correlation.py` |
| `SAXS_Analysis/charmm36m/average_int.py` | `08_saxs_analysis/per_forcefield_saxs_processing/charmm36m/average_scattering_intensity.py` |
| `SAXS_Analysis/charmm36m/charmm36_saxs.py` | `08_saxs_analysis/per_forcefield_saxs_processing/charmm36m/pr_distribution_from_gnom_output.py` |
| `SAXS_Analysis/charmm36m/rg_saxs_morebins.py` | `08_saxs_analysis/per_forcefield_saxs_processing/charmm36m/rg_binned_saxs_2A_bins.py` |
| `SAXS_Analysis/charmm36m/rg_vs_saxs.py` | `08_saxs_analysis/per_forcefield_saxs_processing/charmm36m/rg_binned_saxs_quartiles.py` |
| `SAXS_Analysis/charmm36m/scaling_to_nm.py` | `08_saxs_analysis/per_forcefield_saxs_processing/charmm36m/batch_convert_xvg_angstrom_to_nm.py` |
| `SAXS_Analysis/l10_transition_networks.py` | `08_saxs_analysis/decomposition_levels_L1-L10/L10_state_transition_networks.py` |
| `SAXS_Analysis/l1_rg_state_decomposition.py` | `08_saxs_analysis/decomposition_levels_L1-L10/L1_rg_based_state_decomposition.py` |
| `SAXS_Analysis/l2_secondary_structure_decomposition.py` | `08_saxs_analysis/decomposition_levels_L1-L10/L2_secondary_structure_decomposition.py` |
| `SAXS_Analysis/l3_shape_decomposition.py` | `08_saxs_analysis/decomposition_levels_L1-L10/L3_gyration_tensor_shape_decomposition.py` |
| `SAXS_Analysis/l4_2d_ensemble_decomposition.py` | `08_saxs_analysis/decomposition_levels_L1-L10/L4_2D_rg_kappa2_ensemble_decomposition.py` |
| `SAXS_Analysis/l5_free_energy_landscape.py` | `08_saxs_analysis/decomposition_levels_L1-L10/L5_free_energy_landscape_decomposition.py` |
| `SAXS_Analysis/l6_saxs_weight_decomposition.py` | `08_saxs_analysis/decomposition_levels_L1-L10/L6_saxs_chi2_weight_decomposition.py` |
| `SAXS_Analysis/l7_l8_l9_pca_contacts_overlap.py` | `08_saxs_analysis/decomposition_levels_L1-L10/L7_L8_L9_pca_contacts_ff_overlap.py` |
| `SAXS_Analysis/t1_fig4A_rg_distribution.py` | `08_saxs_analysis/figure_series_tier1_rg_resolved/T1A_rg_distribution.py` |
| `SAXS_Analysis/t1_fig4B_rg_saxs_heatmap.py` | `08_saxs_analysis/figure_series_tier1_rg_resolved/T1B_rg_resolved_saxs_heatmap.py` |
| `SAXS_Analysis/t1_fig4C_rg_kratky_heatmap.py` | `08_saxs_analysis/figure_series_tier1_rg_resolved/T1C_rg_resolved_kratky_heatmap.py` |
| `SAXS_Analysis/t1_fig4D_rg_pr_heatmap.py` | `08_saxs_analysis/figure_series_tier1_rg_resolved/T1D_rg_resolved_pr_heatmap.py` |
| `SAXS_Analysis/t2_fig5ABCD_saxs_validation.py` | `08_saxs_analysis/figure_series_tier2_experimental_validation/T2_chi2_and_experiment_weighted_FEL.py` |
| `SAXS_Analysis/t3_supplementary_S1_S8.py` | `08_saxs_analysis/figure_series_tier3_supplementary/T3_supplementary_S1-S8_sensitivity_and_dimensionality.py` |
| `autocorrelation_map.py` | `07_convergence_diagnostics/autocorrelation_convergence_maps.py` |
| `combined_plots_amber.py` | `09_publication_figures_and_summary/combined_saxs_kratky_pr_panel_amber.py` |
| `combined_plots_amber.ipynb` | `09_publication_figures_and_summary/combined_plots_amber_notebook.ipynb` |
| `contact_utils.py` | `02_contact_and_network_analysis/contact_utils.py` |
| `convergence_analysis.py` | `07_convergence_diagnostics/general_autocorrelation_convergence_analysis.py` |
| `hbond_convergence.py` | `06_hbond_analysis/hbond_seven_test_convergence_suite.py` |
| `make_notebook.py` | `12_utilities/make_notebook.py` (empty file in the original — kept as-is) |
| `output_analysis/exp_vs_md_TEMPLATE.py` | `13_output_analysis_templates/experimental_vs_computed_saxs_template.py` |
| `output_analysis/multi_ff_ss_comparison_TEMPLATE.py` | `13_output_analysis_templates/multi_ff_secondary_structure_template.py` |
| `run_all_python.py` | `12_utilities/run_all_scripts_batch_runner.py` |
| `update_plot_fonts.py` | `12_utilities/update_matplotlib_fonts_batch.py` |

**Note on duplicates kept intentionally:** `02_CN.py` and
`02_circular_and_network_analysis.py` were near-identical scripts in the
original repo (same docstring, minor plotting differences — colorbars and
title strings). Both are preserved (as `_v2` and the base name) so you can
diff them yourself and delete whichever you don't need — nothing was deleted
per your instructions.

## Update, files merged after the original reorganisation

Three scripts that turned out to be byte for byte identical across all three force field folders inside `11_per_forcefield_local_scripts/` were consolidated into one shared copy each, since none of them actually contained anything specific to one force field.

| Original locations, all three identical | New shared location |
|---|---|
| `Amber99-DISP/Rg_Ree_distribution.py`, `Amber99SB-ILDN/Rg_Ree_distribution.py`, `Charmm36/Rg_Ree_distribution.py` | `11_per_forcefield_local_scripts/shared/rg_ree_distribution_histograms.py` |
| `Amber99-DISP/plot_dssp_ensemble.py`, `Amber99SB-ILDN/plot_dssp_ensemble.py`, `Charmm36/plot_dssp_ensemble.py` | `11_per_forcefield_local_scripts/shared/dssp_ensemble_heatmap.py` |
| `Amber99-DISP/python make_ss_fraction.py`, `Amber99SB-ILDN/python make_ss_fraction.py`, `Charmm36/python make_ss_fraction.py` | `11_per_forcefield_local_scripts/shared/make_ss_fraction.py` |

Nothing unique was lost in this step, all three copies of each script were checked with a direct file comparison first and confirmed to be exactly the same before merging. Everything else that looked similar but was not actually identical, for example the two circular network diagram scripts, or the two versions of the stacked conformational ensemble plot, was left exactly as it was, with every version kept.
