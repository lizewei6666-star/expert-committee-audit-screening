# Output files

The ADS reproduction workflow writes CSV and JSON files to `outputs/run_<timestamp>/` unless another output base directory is provided.

Core outputs include:

```text
ads_threeclass_ecas_backbone_raw.csv
ads_threeclass_ecas_backbone_rank.csv
ads_threeclass_ecas_direct_backbone_test_raw.csv
ads_threeclass_ecas_direct_backbone_test_rank.csv
ads_threeclass_ecas_evidence_raw.csv
ads_threeclass_ecas_evidence_rank.csv
ads_threeclass_ecas_final_test_raw.csv
ads_threeclass_ecas_final_test_rank.csv
ads_threeclass_ecas_final_compare_table.csv
ads_threeclass_ecas_direct_vs_ecas_compare.csv
ads_threeclass_ecas_val_test_consistency.csv
ads_threeclass_ecas_meta.json
```

The raw files preserve seed-level results. The rank files report multi-seed mean, standard deviation, and standard error summaries.

The evidence files report the 16 all-off to full ECAS configurations evaluated under the fixed backbone.
