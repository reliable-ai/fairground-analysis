late_excluded_dataset_ids <- c(
  "compas_kaggle",
  "compas_train_test_val_csv",
  "compas_proxy_data_csv"
)

load_res_raw <- function() {
  read_csv("data/agg_8_run_outputs.csv.gz")
}

load_collection <- function(collection_name) {
  # Load a specific collection by name
  file_path <- paste0("output/", collection_name, ".csv")
  if (!file.exists(file_path)) {
    stop("Collection '", collection_name, "' not found at: ", file_path)
  }
  df <- read_csv(file_path)
  df$filename = collection_name
  df
}

load_ann <- function(remove_excluded = TRUE) {
  ann <- load_meta() %>%
    select(starts_with("ann_"))

  if (remove_excluded) {
    ann <- ann %>%
      filter(!(ann_new_dataset_id %in% late_excluded_dataset_ids))
  }

  ann
}

load_meta <- function() {
  # Load full metadata, should probably eventually be superseded by res or ann
  # "NA" is not NA, but rather North America...
  read_csv(
    "data/metadata.csv",
    na = c("")
  )
}

clean_dim_processing <- function(mv_dim_processing) {
  factor(
    mv_dim_processing,
    levels = c(
      "none",
      "pre_DisparateImpactRemover",
      "pre_LFR",
      "in_GridSearchReduction",
      "in_AdversarialDebiasing",
      "in_MetaFairClassifier",
      "in_GerryFairClassifier",
      "post_CalibratedEqOddsPostprocessing"
    ),
    labels = c(
      "Baseline",
      "DisparateImpactRemover (pre)",
      "LFR (pre)",
      "GridSearchReduction (in)",
      "AdversarialDebiasing (in)",
      "MetaFairClassifier (in)",
      "GerryFairClassifier (in)",
      "CalibratedEqOdds (post)"
    )
  )
}

clean_metric_names <- function(metric_names) {
  case_match(
    metric_names,
    "delta_dempar_diff" ~ "F: Demographic Parity Difference",
    "delta_eqodds_diff" ~ "F: Equalized Odds Difference",
    "delta_perf_balanced_accuracy" ~ "P: Balanced Accuracy",
    "delta_perf_f1" ~ "P: F1 Score",
    .default = metric_names
  )
}

clean_res <- function(res_raw, remove_excluded = T) {
  res <- res_raw %>%
    mutate(
      mv_dim_dataset_id = if_else(
        is.na(mv_dim_dataset_id),
        extract_dataset_id_for_errors(mv_dim_datasets),
        mv_dim_dataset_id
      ),
      mv_dim_sensitive = if_else(
        is.na(mv_dim_sensitive),
        extract_sensitive_for_errors(mv_dim_datasets),
        mv_dim_sensitive
      ),
    ) %>%
    mutate(
      # Create a combined case-id
      mv_dim_case_id = paste0(
        mv_dim_dataset_id,
        ":",
        mv_dim_sensitive %>%
          str_replace(stringr::fixed("["), "") %>%
          str_replace(stringr::fixed("]"), "") %>%
          str_replace_all(stringr::fixed('"'), "") %>%
          str_replace(stringr::fixed(", "), ";") %>%
          str_replace(stringr::fixed(","), ";")
      )
    ) %>%
    select(
      # Remove debug_ metadata
      -starts_with("debug_")
    ) %>%
    mutate(
      mv_dim_processing = clean_dim_processing(mv_dim_processing)
    )

  if (remove_excluded) {
    res <- res %>%
      filter(!(mv_dim_dataset_id %in% late_excluded_dataset_ids))
  }

  res
}

extract_dataset_from_case_id <- function(case_id) {
  sapply(case_id, function(id) {
    strsplit(id, ":")[[1]][1]
  }) |>
  as.character()
}

extract_sensitive_from_case_id <- function(case_id) {
  sapply(case_id, function(id) {
    strsplit(id, ":")[[1]][2]
  }) |>
    as.character()
}

calculate_deltas <- function (res) {
  baselines <- res %>%
    filter(mv_dim_processing == "Baseline") %>%
    filter(is.na(mv_error)) %>% # Should be unnecessary, but let's be safe
    select(-mv_dim_processing, -starts_with("mv_error"))

  res_bl <- res %>%
    # Remove baselines
    filter(!(mv_universe_id %in% baselines$mv_universe_id)) %>%
    # Join baselines
    left_join(
      baselines %>%
        select(-mv_universe_id, -starts_with("meta_")),
      by = baselines %>%
        select(starts_with("mv_dim_")) %>%
        colnames(),
      suffix = c("", "_baseline")
    )

  delta <- res_bl %>%
    # Remove errors
    filter(is.na(mv_error)) %>%
    mutate(
      delta_perf_balanced_accuracy = perf_balanced_accuracy - perf_balanced_accuracy_baseline,
      delta_perf_f1 = perf_f1 - perf_f1_baseline,
      delta_eqodds_diff = equalized_odds_difference - equalized_odds_difference_baseline,
      delta_dempar_diff = demographic_parity_difference - demographic_parity_difference_baseline
    )

  delta
}

# Compute relative ranks for a given column (intended for delta scores)
compute_ranks <- function(df, colname, asc = T) {
  df <- df %>%
    group_by(across(all_of(
      df %>%
        select(starts_with("mv_dim")) %>%
        select(-mv_dim_processing) %>%
        colnames()
    ))) %>%
    arrange(across(all_of(colname))) %>%
    mutate(
      rank = min_rank(across(all_of(colname)))
    ) %>%
    ungroup() %>%
    mutate(
      ranking_col = colname
    )

  if (!asc) {
    # Invert ranks for descending
    df$rank <- (max(df$rank) + 1) - df$rank
  }

  df
}

extract_dataset_id_for_errors <- function(mv_dim_datasets) {
  unlist(map(mv_dim_datasets, function(col) {
    if (is.na(col)) {
      return(col)
    } else {
      return(jsonlite::fromJSON(col)$dataset_id)
    }
  }))
}

extract_sensitive_for_errors <- function(mv_dim_datasets) {
  mv_dim_datasets %>%
    str_extract('"sensitive"\\s*:\\s*\\[[^\\]]*\\]') %>%
    str_extract("\\[.*\\]")
}

add_scenario_id <- function(df) {
  # Clean the sensitive column by removing JSON array formatting
  # and combining attributes with semicolons
  cleaned_sensitive <- df$mv_dim_sensitive %>%
    str_replace(stringr::fixed("["), "") %>%
    str_replace(stringr::fixed("]"), "") %>%
    str_replace_all(stringr::fixed('"'), "") %>%
    str_replace_all(stringr::fixed(", "), ";") %>%
    str_replace(stringr::fixed(","), ";")

  # Combine dataset_id and cleaned sensitive with colon
  df$mv_dim_scenario_id = paste0(df$mv_dim_dataset_id, ":", cleaned_sensitive)
  df
}

meta_varname_matching <- c(
  "meta_sens_predictability_roc_auc" = "Predictability of Sens. Attr. (AUC)",
  "meta_average_absolute_correlation" = "Average Absolute Correlation",
  "meta_maximum_absolute_correlation" = "Maximum Absolute Correlation",
  "meta_base_rate_difference" = "Base Rate Difference",
  "meta_base_rate_target_sens_minority" = "Base Rate of Target (Minority)",
  "meta_base_rate_sens_gini" = "Gini Index of Base Rates",
  "meta_prop_cols_bool" = "Prop. of Boolean Columns",
  "meta_prev_sens_difference" = "Diff. in Prevalence of Sens. Attr.",
  "meta_base_rate_target_sens_majority" = "Base Rate of Target (Majority)",
  "meta_base_rate_target" = "Base Rate Target (Overall)",
  "meta_prev_sens_gini" = "Prevalence Sens. Attr. (Gini)",
  "meta_n_rows" = "Number of Rows",
  "meta_pretrans_n_cols" = "No. of Columns (before trans.)",
  "meta_prop_cols_int" = "Prop. of Integer Columns",
  "meta_pretrans_n_rows" = "No. of Rows (before trans.)",
  "meta_base_rate_ratio" = "Ratio of Base Rates",
  "meta_prop_NA_sens_minority" = "Prop. of Missings (Minority)",
  "meta_prev_sens_majority" = "Prevalence of Sens. Attr. (Majority)",
  "meta_n_cols" = "Number of Columns",
  "meta_prev_sens_ratio" = "Prevalence Sens. Ratio",
  "meta_prev_sens_minority" = "Prevalence of Sens. Attr. (Minority)",
  "meta_prop_NA_sens_majority" = "Prop. of Missings (Majority)",
  "meta_prop_cols_float" = "Prop. of Float Columns",
  "meta_pretrans_unique_group_counts_pre_agg" = "Number of Sens. Groups (before trans.)",
  "meta_pretrans_prop_NA_cells" = "Proportion NA Cells (before trans.)",
  "meta_pretrans_prop_NA_rows" = "Proportion NA Rows (before trans.)",
  "meta_pretrans_prop_NA_cols" = "Proportion NA Columns (before trans.)"
)

clean_meta_names <- function(meta_varnames) {
  meta_varnames %>%
    recode(!!!meta_varname_matching)
}

