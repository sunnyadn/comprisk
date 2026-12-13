# Usage: Rscript fit_crr.R IN.csv OUT.csv
suppressPackageStartupMessages(library(cmprsk))
a <- commandArgs(TRUE)
d <- read.csv(a[1])
res <- lapply(split(d, d$rep), function(s) {
  X <- as.matrix(s[c("x1", "x2")])
  f1 <- crr(s$time, s$event, X, cengroup = s$g)
  f0 <- crr(s$time, s$event, X)
  data.frame(rep = s$rep[1], coef = 1:2,
             b_crr_cg = f1$coef, se_crr_cg = sqrt(diag(f1$var)), conv_cg = f1$converged,
             b_crr = f0$coef, se_crr = sqrt(diag(f0$var)), conv = f0$converged)
})
write.csv(do.call(rbind, res), a[2], row.names = FALSE)
