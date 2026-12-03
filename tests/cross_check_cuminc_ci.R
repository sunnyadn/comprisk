# tests/cross_check_cuminc_ci.R
#
# Reference confidence intervals for the cumulative incidence at a time t,
# used by tests/test_cumulative_incidence.py to gate
# `comprisk.cumulative_incidence._cif_interval`.
#
# loglog: tidycmprsk::tidy(cuminc(...)) conf.low / conf.high, the
#   Aalen-Johansen variance with the log(-log) transform (NA when the
#   estimate is 0 or 1).
# conservative: Clopper-Pearson limits with every outcome still unknown at t
#   counted as no target event (lower) or as a target event (upper). This is
#   comprisk's own formula restated with R's qbeta, a transcription check
#   rather than an independent reference.
#
# Output (committed under tests/fixtures/):
#   cuminc_ci.csv -- dataset, group, cause, t, n, estimate, std.error,
#                    conf.low, conf.high, cons.low, cons.high
#
# Usage:
#   Rscript tests/cross_check_cuminc_ci.R
#
# Versions used for the committed fixture:
#   tidycmprsk 1.1.2, cmprsk 2.2-12, R 4.5.x

suppressPackageStartupMessages({
    library(tidycmprsk)
    library(survival)
})

fix_dir <- "tests/fixtures"

conservative <- function(time, event, cause, t, level = 0.95) {
    a <- 1 - level
    n <- length(time)
    e <- sum(event == cause & time <= t)
    u <- sum(event == 0 & time < t)
    low <- if (e == 0) 0 else qbeta(a / 2, e, n - e + 1)
    high <- if (e + u == n) 1 else qbeta(1 - a / 2, e + u + 1, n - e - u)
    c(low, high)
}

reference <- function(name, group, time, event, times) {
    df <- data.frame(time = time, status = factor(event, levels = c(0, sort(unique(event[event > 0])))))
    fit <- cuminc(Surv(time, status) ~ 1, data = df)
    td <- tidy(fit, times = times, conf.level = 0.95)
    out <- data.frame(
        dataset = name, group = group,
        cause = as.integer(as.character(td$outcome)), t = td$time,
        n = length(time), estimate = td$estimate, std.error = td$std.error,
        conf.low = td$conf.low, conf.high = td$conf.high
    )
    cons <- t(mapply(function(c, s) conservative(time, event, c, s), out$cause, out$t))
    out$cons.low <- cons[, 1]
    out$cons.high <- cons[, 2]
    out
}

follic <- read.csv(file.path(fix_dir, "cmprsk_follic_data.csv"))
synth <- read.csv(file.path(fix_dir, "cuminc_synth_data.csv"))

# Reviewer example (pyOpenSci #340): 50 target events among 100 with complete
# follow-up, versus 90 censored before any event and 5 of the other 10 with
# the target event.
full <- list(time = rep(c(1, 2), c(50, 50)), event = rep(c(1, 0), c(50, 50)))
early <- list(time = rep(c(0.5, 1, 2), c(90, 5, 5)), event = rep(c(0, 1, 0), c(90, 5, 5)))

rows <- list(
    reference("follic", "", follic$time, follic$status, c(0.5, 2, 5, 10, 20)),
    reference("review_full", "", full$time, full$event, c(0.5, 1.5, 2.5)),
    reference("review_early", "", early$time, early$event, c(0.5, 1.5, 2.5))
)
for (g in sort(unique(synth$group))) {
    s <- synth[synth$group == g, ]
    rows[[length(rows) + 1]] <- reference("synth", g, s$time, s$event, c(0.25, 0.5, 1, 2))
}
out <- do.call(rbind, rows)
write.csv(out, file.path(fix_dir, "cuminc_ci.csv"), row.names = FALSE)
print(out, digits = 6)
