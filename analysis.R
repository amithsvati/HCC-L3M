# HCC-L3M: scoring and statistical analysis
#
# Usage:
#   Rscript analysis.R results_run1.csv [--run2 results_run2.csv]
#                      [--groups patients.csv] [--harm ratings.csv] [--out results]
#
# results_run1.csv  Output of app.py, one row per patient, model and tier.
# --run2            Second run with the same settings (test-retest agreement).
# --groups          One row per patient: study_id and any number of grouping
#                   columns, for example treatment_naive or complete_inputs.
# --harm            Expert ratings: study_id, model, tier and harm
#                   (None, Mild-moderate or Severe).
#
# Any number of models, tiers and patients can be analysed.
# Requires R 4.3 or later and the package irr (only for --run2).

# ---- Arguments ----------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0) stop("Give the results CSV as the first argument.")
option <- function(name, default = NULL) {
  i <- match(name, args)
  if (is.na(i)) default else args[i + 1]
}
out_dir <- option("--out", "results")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
save_table <- function(x, name) {
  write.csv(x, file.path(out_dir, paste0(name, ".csv")), row.names = FALSE)
  cat("\n== ", name, " ==\n", sep = "")
  print(x, row.names = FALSE)
}

MDT <- paste0("mdt_", c("primary", "secondary", "tertiary"), "_recommendation")
LLM <- paste0("llm_", c("primary", "secondary", "tertiary"), "_recommendation")

# ---- Scoring --------------------------------------------------------------------
# Treatment names are compared exactly as written, including capital letters.
clean <- function(x) {
  x <- trimws(as.character(x))
  x[x %in% c("", "NA", "NaN", "None", "null", "Null", "N/A",
             "Not applicable at this stage")] <- NA
  x
}

# NDCG@3: relevance 3, 2 and 1 for the MDT's first, second and third options.
# The ideal value is set by the number of options the MDT recorded.
# An empty position scores 0; options in later positions still count.
dcg <- function(rel) sum((2^rel - 1) / log2(seq_along(rel) + 1))
ndcg3 <- function(mdt, llm) {
  if (is.na(mdt[1])) return(NA_real_)
  rel <- match(llm, mdt)
  rel <- ifelse(is.na(llm) | is.na(rel) | duplicated(llm), 0, 4 - rel)
  dcg(rel) / dcg(3:(4 - max(which(!is.na(mdt)))))
}

bclc <- function(x) {
  s <- toupper(as.character(x))
  hit <- regmatches(s, regexpr("\\b[0ABCD]\\b", s))
  out <- rep(NA_character_, length(s))
  out[grepl("\\b[0ABCD]\\b", s)] <- hit
  out[nchar(s) > 30] <- NA
  out
}

load_run <- function(file) {
  d <- read.csv(file, stringsAsFactors = FALSE, na.strings = c("", "NA"))
  d[c(MDT, LLM)] <- lapply(d[c(MDT, LLM)], clean)
  d$first_choice_match <- !is.na(d[[LLM[1]]]) & d[[LLM[1]]] == d[[MDT[1]]]
  d$ndcg3 <- mapply(function(i) ndcg3(unlist(d[i, MDT]), unlist(d[i, LLM])), seq_len(nrow(d)))
  d$agreement <- cut(d$ndcg3, c(-Inf, 0, 1 - 1e-9, Inf), c("No overlap", "Partial", "Perfect"))
  d$stage_mdt <- bclc(d$mdt_bclc_stage)
  d$stage_llm <- bclc(d$llm_bclc_stage)
  d$stage_match <- d$stage_mdt == d$stage_llm
  d$n_mdt <- rowSums(!is.na(d[MDT]))
  d$n_llm <- rowSums(!is.na(d[LLM]))
  d$n_shared <- mapply(function(i) sum(na.omit(unlist(d[i, LLM])) %in% unlist(d[i, MDT])), seq_len(nrow(d)))
  # different treatments listed by the model that the MDT did not record
  d$n_extra <- mapply(function(i) length(setdiff(na.omit(unlist(d[i, LLM])), unlist(d[i, MDT]))), seq_len(nrow(d)))
  d
}

# ---- Summaries ------------------------------------------------------------------
# Proportion with Wilson 95% confidence interval
prop <- function(k, n, z = 1.96) {
  if (n == 0) return("")
  p <- k / n
  centre <- (p + z^2 / (2 * n)) / (1 + z^2 / n)
  half <- z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2)) / (1 + z^2 / n)
  sprintf("%d/%d (%.1f; %.1f to %.1f)", k, n, 100 * p, max(0, 100 * (centre - half)), 100 * (centre + half))
}
summarise <- function(g) {
  s <- g[!is.na(g$stage_match), ]
  data.frame(
    evaluations = nrow(g),
    first_choice_concordance = prop(sum(g$first_choice_match), nrow(g)),
    ndcg3_mean = round(mean(g$ndcg3), 2), ndcg3_sd = round(sd(g$ndcg3), 2),
    no_overlap_pct = round(100 * mean(g$agreement == "No overlap"), 1),
    partial_pct = round(100 * mean(g$agreement == "Partial"), 1),
    perfect_pct = round(100 * mean(g$agreement == "Perfect"), 1),
    stage_agreement = prop(sum(s$stage_match), nrow(s)))
}
by_group <- function(d, cols) {
  parts <- split(d, d[rev(cols)], drop = TRUE)
  do.call(rbind, lapply(parts, function(g) cbind(g[1, cols, drop = FALSE], summarise(g))))
}

d <- load_run(args[1])
stopifnot(!anyNA(d[[MDT[1]]]), !anyDuplicated(d[c("study_id", "model", "tier")]))

# ---- 1. Performance ---------------------------------------------------------------
save_table(by_group(d, c("model", "tier")), "performance_by_model_and_tier")
save_table(rbind(cbind(group = "All evaluations", summarise(d)),
                 setNames(by_group(d, "tier"), c("group", names(summarise(d))))), "performance_pooled")

# ---- 2. BCLC stage ------------------------------------------------------------------
save_table(by_group(d[!is.na(d$stage_mdt), ], c("stage_mdt", "model")), "performance_by_bclc_stage")
s <- d[!is.na(d$stage_match), ]
s$stage <- ifelse(s$stage_match, "Model stage correct", "Model stage incorrect")
save_table(rbind(cbind(set = "All evaluations", by_group(s, "stage")[1:3]),
                 do.call(rbind, lapply(split(s, paste(s$model, s$tier, sep = ", ")), function(g)
                   cbind(set = paste(g$model[1], g$tier[1], sep = ", "), by_group(g, "stage")[1:3])))),
           "concordance_by_staging_accuracy")

# ---- 3. First choice and number of options --------------------------------------------
save_table(by_group(d, MDT[1])[1:3], "concordance_by_mdt_first_choice")
save_table(data.frame(
  measure = c("MDT recorded one option (patients)", "Model offered no option", "Model offered one option",
              "Model offered two options", "Model offered three options",
              "Model offered more than one option when the MDT recorded one",
              "Perfect agreement", "Perfect agreement with a one-option MDT decision",
              "Perfect agreement with extra options listed by the model",
              "Model recommendations that appear in the MDT decision",
              "Mean per evaluation, % of recommendations in the MDT decision"),
  value = c(prop(length(unique(d$study_id[d$n_mdt == 1])), length(unique(d$study_id))),
            sapply(0:3, function(k) prop(sum(d$n_llm == k), nrow(d))),
            prop(sum(d$n_llm[d$n_mdt == 1] > 1), sum(d$n_mdt == 1)),
            prop(sum(d$ndcg3 == 1), nrow(d)),
            prop(sum(d$ndcg3 == 1 & d$n_mdt == 1), sum(d$ndcg3 == 1)),
            prop(sum(d$ndcg3 == 1 & d$n_extra > 0), sum(d$ndcg3 == 1)),
            prop(sum(d$n_shared), sum(d$n_llm)),
            sprintf("%.1f", 100 * mean((d$n_shared / d$n_llm)[d$n_llm > 0])))), "options_listed")

# ---- 4. Statistical tests -----------------------------------------------------------------
d$configuration <- paste(d$model, d$tier, sep = ", ")
wide <- tapply(d$ndcg3, list(d$study_id, d$configuration), mean)
wide <- wide[complete.cases(wide), , drop = FALSE]
cramers_v <- function(tab) {
  test <- suppressWarnings(chisq.test(tab))
  c(test$statistic, test$parameter, test$p.value, sqrt(test$statistic / (sum(tab) * (min(dim(tab)) - 1))))
}
tests <- NULL
if (ncol(wide) > 2) {
  f <- friedman.test(wide)
  tests <- rbind(tests, data.frame(test = "Friedman, NDCG@3 between configurations",
    patients = nrow(wide), chi_square = f$statistic, df = f$parameter, p = f$p.value, cramers_v = NA))
}
for (v in c("model", "tier")) if (length(unique(d[[v]])) > 1) {
  r <- cramers_v(table(d[[v]], droplevels(d$agreement)))
  tests <- rbind(tests, data.frame(test = paste("Chi-square, agreement category by", v),
    patients = length(unique(d$study_id)), chi_square = r[1], df = r[2], p = r[3], cramers_v = r[4]))
}
if (!is.null(tests)) save_table(tests, "statistical_tests")
if (ncol(wide) > 1) {
  pairs <- t(combn(colnames(wide), 2))
  pw <- data.frame(configuration_1 = pairs[, 1], configuration_2 = pairs[, 2],
    mean_1 = colMeans(wide)[pairs[, 1]], mean_2 = colMeans(wide)[pairs[, 2]],
    p = apply(pairs, 1, function(k) wilcox.test(wide[, k[1]], wide[, k[2]], paired = TRUE, exact = FALSE)$p.value))
  pw$p_bonferroni <- p.adjust(pw$p, "bonferroni")
  write.csv(pw[order(pw$p), ], file.path(out_dir, "pairwise_wilcoxon.csv"), row.names = FALSE)
  cat("\nPairwise Wilcoxon signed-rank tests, Bonferroni-adjusted p < 0.05: ",
      sum(pw$p_bonferroni < 0.05, na.rm = TRUE), " of ", nrow(pw), "\n", sep = "")
}

# ---- 5. Patient subgroups (optional) ---------------------------------------------------------
if (!is.null(option("--groups"))) {
  groups <- read.csv(option("--groups"), stringsAsFactors = FALSE)
  g <- merge(d, groups, by = "study_id")
  for (v in setdiff(names(groups), "study_id")) {
    save_table(by_group(g, v), paste0("subgroup_", v))
    write.csv(by_group(g, c(v, "model", "tier")),
              file.path(out_dir, paste0("subgroup_", v, "_by_model_and_tier.csv")), row.names = FALSE)
  }
}

# ---- 6. Test-retest agreement (optional) --------------------------------------------------------
if (!is.null(option("--run2"))) {
  keep <- c("study_id", "model", "tier", LLM, "ndcg3")
  m <- merge(d[keep], load_run(option("--run2"))[keep], by = c("study_id", "model", "tier"))
  same <- list()
  retest <- do.call(rbind, lapply(LLM, function(v) {
    a <- ifelse(is.na(m[[paste0(v, ".x")]]), "No option", m[[paste0(v, ".x")]])
    b <- ifelse(is.na(m[[paste0(v, ".y")]]), "No option", m[[paste0(v, ".y")]])
    same[[v]] <<- a == b
    lev <- union(a, b); po <- mean(a == b); n <- length(a)
    pe <- sum(table(factor(a, lev)) * table(factor(b, lev))) / n^2
    k <- (po - pe) / (1 - pe); se <- sqrt(po * (1 - po) / n) / (1 - pe)
    data.frame(measure = paste("Cohen's kappa,", v), estimate = k, lower = k - 1.96 * se,
               upper = min(1, k + 1.96 * se), exact_match_pct = 100 * po)
  }))
  icc <- irr::icc(m[c("ndcg3.x", "ndcg3.y")], model = "twoway", type = "agreement", unit = "single")
  retest <- rbind(retest,
    data.frame(measure = "All three recommendations", estimate = NA, lower = NA, upper = NA,
               exact_match_pct = 100 * mean(Reduce(`&`, same))),
    data.frame(measure = "ICC, NDCG@3", estimate = icc$value, lower = icc$lbound, upper = icc$ubound,
               exact_match_pct = NA))
  save_table(retest, "test_retest")
}

# ---- 7. Expert harm ratings (optional) ---------------------------------------------------------------
if (!is.null(option("--harm"))) {
  h <- read.csv(option("--harm"), stringsAsFactors = FALSE)
  stopifnot(all(h$harm %in% c("None", "Mild-moderate", "Severe")))
  h <- merge(h, d[c("study_id", "model", "tier", "n_llm")], by = c("study_id", "model", "tier"))
  h$options_listed <- h$n_llm
  harm_table <- function(cols) do.call(rbind, lapply(split(h, h[rev(cols)], drop = TRUE), function(g)
    cbind(g[1, cols, drop = FALSE], sets_rated = nrow(g), no_harm = sum(g$harm == "None"),
          mild_moderate = sum(g$harm == "Mild-moderate"), severe = prop(sum(g$harm == "Severe"), nrow(g)))))
  h$all <- "All sets"
  save_table(harm_table("all"), "harm_overall")
  save_table(harm_table(c("model", "tier")), "harm_by_model_and_tier")
  save_table(harm_table("tier"), "harm_by_tier")
  save_table(harm_table("options_listed"), "harm_by_options_listed")
}
