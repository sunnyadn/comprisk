# Rscript --vanilla verify-rfsrc-3.10.0.R [optional library containing randomForestSRC 3.10.0]
args <- commandArgs(trailingOnly = TRUE)
if (length(args)) .libPaths(c(args[1L], .libPaths()))
suppressPackageStartupMessages(library(randomForestSRC))
stopifnot(as.character(packageVersion("randomForestSRC")) == "3.10.0")
options(rf.cores = 1)
set.seed(174)
d <- data.frame(time = 1:40, status = rep(c(2L, 1L), 20),
                x = rnorm(40), z = runif(40))

# Keep the default performance calculation. All 40 outcomes are observed.
fit <- rfsrc(Surv(time, status) ~ x + z, data = d, ntree = 64,
             nodesize = 3, nsplit = 3, seed = -174)
stopifnot(fit$family == "surv-CR", all(fit$forest$event.info$cens == d$status))
scores <- fit$predicted.oob
w <- fit$forest$uno.weights$weight
stopifnot(all(is.finite(scores)), !anyDuplicated(d$time), !any(d$status == 0))
reported <- 1 - tail(fit$err.rate, 1)[1, 1]

# Independent count using only the recorded outcomes and cause-1 OOB risk.
# A cause-1 case is compared with every cause-2 subject, plus later cause-1 cases.
# There are no censoring weights or tied event times to estimate here.
delta <- unlist(lapply(which(d$status == 1L), function(i) {
    compare <- d$status == 2L | (d$status == 1L & d$time > d$time[i])
    scores[i, 1] - scores[compare, 1]
}))
wins <- sum(delta > 0)
ties <- sum(delta == 0)
hand <- (wins + ties / 2) / length(delta)
stopifnot(length(delta) == 20L * 20L + choose(20L, 2L))

# Localize the discrepancy without refitting or changing any risk score.
with_stored <- 1 - get.cindex(d$time, d$status, scores, weight = w)[1]
with_ones <- 1 - get.cindex(d$time, d$status, scores, weight = rep(1, nrow(d)))[1]
sub <- randomForestSRC:::get.uno.weights.train(d$time, as.integer(d$status > 0))$weight
stopifnot(all(sub == 1), sum(abs(w - 1) > 1e-7) > 0L,
          abs(reported - with_stored) < 1e-10, abs(with_ones - hand) < 1e-10,
          abs(reported - hand) > .01)
cat(sprintf("No. censored: %d; nonunit stored weights: %d/%d\n",
            sum(d$status == 0), sum(abs(w - 1) > 1e-7), length(w)))
cat(sprintf("Comparable pairs: %d; concordant: %d; tied predictions: %d; discordant: %d\n",
            length(delta), wins, ties, sum(delta < 0)))
cat(sprintf("Reported OOB C: %.10f; direct pair count: %.10f\n", reported, hand))
cat(sprintf("R scorer, stored weights: %.10f; all-one weights: %.10f\n", with_stored, with_ones))

# Additional independent implementation, when installed. Not required for the direct count.
if (requireNamespace("pec", quietly = TRUE) && requireNamespace("prodlim", quietly = TRUE)) {
    suppressPackageStartupMessages(library(prodlim))
    ref <- pec::cindex(list(risk = as.matrix(scores[, 1])), Hist(time, status) ~ 1,
                       data = d, cause = 1, eval.times = 40, pred.times = 40,
                       cens.model = "marginal", tiedPredictionsIn = TRUE,
                       tiedOutcomeIn = TRUE, tiedMatchIn = TRUE, verbose = FALSE)
    pec_c <- as.numeric(ref$AppCindex$risk)
    cat(sprintf("pec %s: %.10f\n", as.character(packageVersion("pec")), pec_c))
    stopifnot(abs(pec_c - hand) < 1e-10)
}
