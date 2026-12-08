# tests/cross_check_pec_cindex.R
#
# Reference values for comprisk's cause-specific concordance (Wolbers et al.
# 2014, eq. 3.4) from pec::cindex(..., cause=, cens.model="marginal").
# Writes tests/fixtures/pec_cindex_data.csv (stacked datasets) and
# tests/fixtures/pec_cindex.csv (dataset, cause, tau, C).
#
# Usage: Rscript tests/cross_check_pec_cindex.R   (pec 2025.6.24, R 4.5.x)

suppressPackageStartupMessages({library(pec); library(prodlim); library(survival)})
set.seed(20261206)
mk <- function(name, n, cens_rate = 0.5, tie = 0, score_tie = FALSE, comp_rate = 0.7) {
  x <- rnorm(n)
  t1 <- rexp(n, exp(x)); t2 <- rexp(n, comp_rate)
  tc <- if (cens_rate > 0) rexp(n, cens_rate) else rep(Inf, n)
  time <- pmin(t1, t2, tc)
  status <- ifelse(t1 <= pmin(t2, tc), 1, ifelse(t2 <= tc, 2, 0))
  if (tie > 0) time <- ceiling(time / tie) * tie
  risk <- x + rnorm(n, sd = 0.5)
  if (score_tie) risk <- round(risk)
  data.frame(dataset = name, time = time, status = status, risk = risk)
}
d <- rbind(
  mk("continuous", 80),
  mk("tied_times", 80, tie = 0.25),
  mk("no_censoring", 60, cens_rate = 0),
  mk("heavy_censoring", 120, cens_rate = 2.5),
  mk("tied_scores", 80, score_tie = TRUE),
  mk("tied_everything", 100, tie = 0.5, score_tie = TRUE)
)
write.csv(d, "tests/fixtures/pec_cindex_data.csv", row.names = FALSE)
out <- list()
for (nm in unique(d$dataset)) {
  s <- d[d$dataset == nm, ]
  for (cause in 1:2) for (tau in c(unname(quantile(s$time, 0.5)), max(s$time))) {
    m <- matrix(s$risk, ncol = 1)
    r <- suppressWarnings(suppressMessages(cindex(list(m = m), formula = Hist(time, status) ~ 1,
      data = s, cause = cause, eval.times = tau, cens.model = "marginal", verbose = FALSE)))
    out[[length(out) + 1]] <- data.frame(dataset = nm, cause = cause, tau = tau, C = r$AppCindex$m)
  }
}
res <- do.call(rbind, out)
write.csv(res, "tests/fixtures/pec_cindex.csv", row.names = FALSE)
print(res, digits = 10)
